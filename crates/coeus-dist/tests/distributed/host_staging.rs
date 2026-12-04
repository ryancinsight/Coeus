//! Real-transport value and staging budgets for host collectives.

use super::support::loopback_meshes;
use coeus_core::SequentialBackend;
use coeus_dist::{Communicator, LocalCommunicator, Sum, TcpCommunicator};
use coeus_tensor::Tensor;
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::thread;
use tracing::info_span;

struct CountingAllocator;

thread_local! {
    // Count only exact-sized payload allocations on the rank executing the call.
    static PAYLOAD: Cell<(usize, usize)> = const { Cell::new((0, 0)) };
}

// SAFETY: allocation and deallocation forward the original arguments to System.
// The thread-local counter performs no allocations and does not change pointers.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = PAYLOAD.try_with(|counter| {
            let (bytes, count) = counter.get();
            if layout.size() == bytes {
                counter.set((bytes, count.saturating_add(1)));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

fn payload_allocations(bytes: usize, run: impl FnOnce()) -> usize {
    PAYLOAD.set((bytes, 0));
    run();
    PAYLOAD.replace((0, 0)).1
}

fn on_ranks<C: Send>(ranks: Vec<C>, check: impl Fn(C) + Sync) {
    thread::scope(|scope| {
        let check = &check;
        for rank in ranks {
            scope.spawn(move || {
                let subscriber = tracing_subscriber::fmt()
                    .with_test_writer()
                    .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
                    .finish();
                tracing::subscriber::with_default(subscriber, || check(rank));
            });
        }
    });
}

fn check_rank_order<C: Communicator>(comm: &C) {
    let backend = SequentialBackend::new();
    let rank = comm.rank();
    let midpoint = 2.0f64.powi(53);
    let inputs = [[midpoint, 3.], [1., -4.], [-midpoint, 6.]];
    let (mut all, mut rooted, mut empty, scatter_input, mut scattered) = info_span!("arrange")
        .in_scope(|| {
            (
                Tensor::from_slice_on([2], &inputs[rank], &backend).unwrap(),
                Tensor::from_slice_on([2], &inputs[rank], &backend).unwrap(),
                Tensor::<f64, _>::zeros_on([0], &backend).unwrap(),
                if rank == 1 {
                    [19u32, 31, 47]
                        .map(|value| Tensor::from_slice_on([1], &[value], &backend).unwrap())
                        .to_vec()
                } else {
                    Vec::new()
                },
                Tensor::<u32, _>::zeros_on([1], &backend).unwrap(),
            )
        });
    info_span!("act").in_scope(|| {
        comm.all_reduce::<_, _, Sum>(&mut all, &backend).unwrap();
        comm.scatter(&mut scattered, &scatter_input, 1, &backend)
            .unwrap();
        comm.all_reduce::<_, _, Sum>(&mut empty, &backend).unwrap();
        comm.reduce::<_, _, Sum>(&mut rooted, 0, &backend).unwrap();
    });
    info_span!("assert").in_scope(|| {
        // The first lane rounds the midpoint to the even endpoint, then
        // cancels exactly. The small second lane adds exactly throughout.
        let ordered = [0., 5.];
        assert_eq!(all.as_slice(), &ordered);
        assert_eq!(all.as_slice()[0].to_bits(), 0.0f64.to_bits());
        assert_eq!(
            rooted.as_slice(),
            if rank == 0 { &ordered } else { &inputs[rank] }
        );
        assert_eq!(scattered.as_slice(), &[[19, 31, 47][rank]]);
        assert!(empty.as_slice().is_empty());
    });
}

#[test]
fn unequal_inputs_match_serial_rank_order_on_both_transports() {
    on_ranks(LocalCommunicator::create_cluster(3), |comm| {
        check_rank_order(&comm)
    });
    on_ranks(
        loopback_meshes(3)
            .into_iter()
            .map(TcpCommunicator::new)
            .collect(),
        |mut comm| {
            check_rank_order(&comm);
            comm.barrier().unwrap();
            comm.shutdown();
        },
    );
}

#[test]
fn local_reductions_allocate_only_the_published_payload_per_rank() {
    const WIDTH: usize = 4093;
    on_ranks(LocalCommunicator::create_cluster(3), |comm| {
        let backend = SequentialBackend::new();
        let rank = comm.rank();
        let input = [1u32, 3, 5][rank];
        let (mut all, mut rooted) = info_span!("arrange").in_scope(|| {
            let values = vec![input; WIDTH];
            (
                Tensor::from_slice_on([WIDTH], &values, &backend).unwrap(),
                Tensor::from_slice_on([WIDTH], &values, &backend).unwrap(),
            )
        });
        let (all_payloads, rooted_payloads) = info_span!("act").in_scope(|| {
            let bytes = WIDTH * size_of::<u32>();
            (
                payload_allocations(bytes, || {
                    comm.all_reduce::<_, _, Sum>(&mut all, &backend).unwrap();
                }),
                payload_allocations(bytes, || {
                    comm.reduce::<_, _, Sum>(&mut rooted, 1, &backend).unwrap();
                }),
            )
        });
        info_span!("assert").in_scope(|| {
            assert!(all.as_slice().iter().all(|&value| value == 9));
            let expected = if rank == 1 { 9 } else { input };
            assert!(rooted.as_slice().iter().all(|&value| value == expected));
            assert_eq!(all_payloads, 1, "rank {rank} all-reduce payloads");
            assert_eq!(rooted_payloads, 1, "rank {rank} rooted payloads");
        });
    });
}

#[test]
fn tcp_all_gather_materializes_each_strided_input_once() {
    const ROWS: usize = 509;
    on_ranks(loopback_meshes(2), |mesh| {
        let mut comm = TcpCommunicator::new(mesh);
        let backend = SequentialBackend::new();
        let (input, mut output) = info_span!("arrange").in_scope(|| {
            let rank_input = [7u32, 23][comm.rank()];
            let mut data = Vec::with_capacity(ROWS * 4);
            for row in 0..ROWS {
                let row = u32::try_from(row).unwrap();
                data.extend([211, rank_input + row, rank_input + 2 * row, 313]);
            }
            let input = Tensor::from_slice_on([ROWS, 4], &data, &backend)
                .unwrap()
                .slice(&[(0, ROWS), (1, 3)]);
            assert!(!input.is_contiguous());
            let output =
                std::array::from_fn::<_, 2, _>(|_| Tensor::zeros_on([ROWS, 2], &backend).unwrap());
            (input, output)
        });
        let (materializations, backing_copies) = info_span!("act").in_scope(|| {
            let mut gather = |width| {
                payload_allocations(ROWS * width * size_of::<u32>(), || {
                    comm.all_gather(&input, &mut output, &backend).unwrap();
                })
            };
            (gather(2), gather(4))
        });
        info_span!("assert").in_scope(|| {
            for (rank_input, tensor) in [7, 23].into_iter().zip(&output) {
                for (row, values) in tensor.as_slice().chunks_exact(2).enumerate() {
                    let row = u32::try_from(row).unwrap();
                    assert_eq!(values, &[rank_input + row, rank_input + 2 * row]);
                }
            }
            assert_eq!(materializations, 1);
            assert_eq!(backing_copies, 0, "strided CPU input borrows its backing");
        });
        comm.shutdown();
    });
}

#[test]
fn tcp_divergent_collectives_and_roots_fail_at_the_io_boundary() {
    use coeus_dist::{CollectiveError, MeshDeadlines, TcpMesh, TcpMeshError};
    use std::num::NonZeroUsize;
    use std::time::{Duration, Instant};

    const IO: Duration = Duration::from_millis(250);
    for different_collectives in [false, true] {
        let meshes = TcpMesh::create_loopback_cluster(
            NonZeroUsize::new(2).unwrap(),
            MeshDeadlines::DEFAULT.with_io(IO),
        )
        .unwrap();
        on_ranks(meshes, |mesh| {
            let mut comm = TcpCommunicator::new(mesh);
            let rank = comm.rank();
            let backend = SequentialBackend::new();
            let mut tensor = info_span!("arrange")
                .in_scope(|| Tensor::from_slice_on([2], &[19u32, 31], &backend).unwrap());
            let (failure, elapsed) =
                info_span!("act", rank, different_collectives).in_scope(|| {
                    let start = Instant::now();
                    let result = if different_collectives && rank == 1 {
                        comm.barrier().map_err(CollectiveError::Communicator)
                    } else {
                        comm.broadcast(&mut tensor, rank, &backend)
                    };
                    (result.unwrap_err(), start.elapsed())
                });
            info_span!("assert").in_scope(|| {
                assert!(elapsed < Duration::from_secs(5), "{elapsed:?}");
                match failure {
                    CollectiveError::Communicator(TcpMeshError::RecvTimedOut {
                        rank: failed_rank,
                        peer,
                        deadline,
                        ..
                    }) => {
                        assert_eq!((failed_rank, peer, deadline), (rank, 1 - rank, IO));
                    }
                    CollectiveError::Communicator(TcpMeshError::Recv {
                        rank: failed_rank,
                        peer,
                        source,
                        ..
                    }) => {
                        assert_eq!((failed_rank, peer), (rank, 1 - rank));
                        assert!(matches!(
                            source.kind(),
                            std::io::ErrorKind::UnexpectedEof | std::io::ErrorKind::ConnectionReset
                        ));
                    }
                    other => panic!("expected the receive deadline or peer close, got {other:?}"),
                }
                assert_eq!(tensor.as_slice(), &[19, 31]);
                assert!(matches!(
                    comm.barrier(),
                    Err(TcpMeshError::LinkPoisoned { .. })
                ));
            });
            comm.shutdown();
        });
    }
}

#[test]
fn local_scatter_moves_one_payload_to_each_rank() {
    const RANKS: usize = 3;
    const WIDTH: usize = 4093;
    const ROOT: usize = 1;
    let seeds = [19u32, 47, 83];
    on_ranks(LocalCommunicator::create_cluster(RANKS), |comm| {
        let backend = SequentialBackend::new();
        let rank = comm.rank();
        let (inputs, mut received) = info_span!("arrange").in_scope(|| {
            let mut inputs = Vec::new();
            if rank == ROOT {
                for (rank, seed) in seeds.into_iter().enumerate() {
                    let values = (0..WIDTH).map(|i| seed + u32::try_from(i).unwrap());
                    let input = if rank == 2 {
                        let backing: Vec<_> = values.flat_map(|x| [991, x]).collect();
                        Tensor::from_slice_on([WIDTH, 2], &backing, &backend)
                            .unwrap()
                            .slice(&[(0, WIDTH), (1, 2)])
                    } else {
                        Tensor::from_slice_on([WIDTH], &values.collect::<Vec<_>>(), &backend)
                            .unwrap()
                    };
                    inputs.push(input);
                }
            }
            let received = Tensor::zeros_on([WIDTH], &backend).unwrap();
            (inputs, received)
        });

        let counts = info_span!("act").in_scope(|| {
            let mut scatter = |width| {
                payload_allocations(width * size_of::<u32>(), || {
                    comm.scatter(&mut received, &inputs, ROOT, &backend)
                        .unwrap();
                })
            };
            [scatter(WIDTH), scatter(RANKS * WIDTH)]
        });
        info_span!("assert").in_scope(|| {
            for (i, &value) in received.as_slice().iter().enumerate() {
                assert_eq!(value, seeds[rank] + u32::try_from(i).unwrap());
            }
        });

        // Reuse the same staging slots immediately, without an external barrier.
        info_span!("act").in_scope(|| {
            comm.all_reduce::<_, _, Sum>(&mut received, &backend)
                .unwrap();
        });
        info_span!("assert").in_scope(|| {
            for (i, &value) in received.as_slice().iter().enumerate() {
                assert_eq!(value, 149 + 3 * u32::try_from(i).unwrap());
            }
            let expected = if rank == ROOT { [RANKS, 0] } else { [0, 0] };
            assert_eq!(
                counts, expected,
                "rank {rank} payload and aggregate allocations"
            );
        });
    });
}
