use coeus_core::SequentialBackend;
use coeus_ops::shape::{broadcast_to, flip, masked_fill, nonzero, roll, sort, tril, triu};
use coeus_tensor::Tensor;
use tracing::{info, info_span};
use tracing_subscriber::fmt::format::FmtSpan;

use super::{allocations_during, oracle_guard};

type CpuTensor = Tensor<f64, SequentialBackend>;

fn trace(test: impl FnOnce()) {
    let subscriber = tracing_subscriber::fmt()
        .with_test_writer()
        .with_span_events(FmtSpan::FULL)
        .finish();
    tracing::subscriber::with_default(subscriber, test);
}

fn tensor(shape: &[usize], values: &[f64]) -> CpuTensor {
    CpuTensor::from_slice(shape, values).expect("CPU tensor allocation")
}

fn grid(batches: usize, value: impl Fn(usize, usize, usize) -> f64) -> Vec<f64> {
    let mut values = Vec::new();
    for batch in 0..batches {
        for row in 0..3 {
            for col in 0..4 {
                values.push(value(batch, row, col));
            }
        }
    }
    values
}

fn value(batch: usize, row: usize, col: usize) -> f64 {
    (12 * batch + 3 * col + row + 1) as f64
}

fn strided(batches: usize) -> CpuTensor {
    let data: Vec<_> = (1..=12 * batches).map(|n| n as f64).collect();
    tensor(&[batches, 4, 3], &data).t_nd()
}

fn assert_tensor(actual: &CpuTensor, expected: &CpuTensor) {
    assert_eq!(actual.shape(), expected.shape());
    assert_eq!(actual.as_slice(), expected.as_slice());
}

fn budget<I, const N: usize>(
    fixture: impl Fn(usize) -> (I, [CpuTensor; N]),
    run: impl Fn(&I, &SequentialBackend) -> [CpuTensor; N],
) {
    trace(|| {
        let _guard = oracle_guard();
        let backend = SequentialBackend::new();
        let surplus = [4, 128].map(|batches| {
            let (input, expected) = info_span!("arrange", batches).in_scope(|| fixture(batches));
            let results_only = || {
                expected.each_ref().map(|result| {
                    CpuTensor::from_slice_on(result.shape(), result.as_slice(), &backend)
                        .expect("CPU result allocation")
                })
            };
            let (actual, gross, results) = info_span!("act", batches).in_scope(|| {
                drop(run(&input, &backend));
                drop(results_only());
                let gross = allocations_during(|| run(&input, &backend));
                let results = allocations_during(results_only);
                (run(&input, &backend), gross, results)
            });
            info_span!("assert", batches).in_scope(|| {
                for (actual, expected) in actual.iter().zip(&expected) {
                    assert_tensor(actual, expected);
                }
                let scratch = gross
                    .checked_sub(results)
                    .expect("result allocation included");
                info!(gross, results, scratch);
                scratch
            })
        });
        info_span!("assert").in_scope(|| {
            assert_eq!(surplus[0], surplus[1], "scratch allocations grew with work");
        });
    });
}

#[test]
fn flip_allocations() {
    budget(
        |batches| {
            let expected = grid(batches, |batch, row, col| value(batch, 2 - row, col));
            (strided(batches), [tensor(&[batches, 3, 4], &expected)])
        },
        |input, backend| [flip(input, 1, backend).expect("flip")],
    );
}

#[test]
fn roll_allocations() {
    budget(
        |batches| {
            // On a three-element axis, MIN + MAX = -1. On the four-element
            // axis a shift of -1 likewise reads the next source position.
            let expected = grid(batches, |batch, row, col| {
                value(batch, (row + 1) % 3, (col + 1) % 4)
            });
            (strided(batches), [tensor(&[batches, 3, 4], &expected)])
        },
        |input, backend| {
            [roll(input, &[isize::MIN, -1, isize::MAX], &[1, 2, 1], backend).expect("roll")]
        },
    );
}

#[test]
fn broadcast_allocations() {
    budget(
        |batches| {
            let input = strided(batches).slice(&[(0, batches), (1, 2), (0, 4)]);
            let expected = grid(batches, |batch, _, col| value(batch, 1, col));
            (input, [tensor(&[batches, 3, 4], &expected)])
        },
        |input, backend| {
            [broadcast_to(input, &[input.shape()[0], 3, 4], backend).expect("broadcast")]
        },
    );
}

#[test]
fn tril_allocations() {
    budget(
        |batches| {
            let expected = grid(batches, |batch, row, col| {
                if col <= row + 1 {
                    value(batch, row, col)
                } else {
                    0.0
                }
            });
            (strided(batches), [tensor(&[batches, 3, 4], &expected)])
        },
        |input, backend| [tril(input, 1, backend).expect("lower triangle")],
    );
}

#[test]
fn triu_allocations() {
    budget(
        |batches| {
            let expected = grid(batches, |batch, row, col| {
                if col + 1 >= row {
                    value(batch, row, col)
                } else {
                    0.0
                }
            });
            (strided(batches), [tensor(&[batches, 3, 4], &expected)])
        },
        |input, backend| [triu(input, -1, backend).expect("upper triangle")],
    );
}

#[test]
fn nonzero_allocations() {
    budget(
        |batches| {
            let mut values = vec![0.0; 12 * batches];
            values[0] = -2.0;
            *values.last_mut().expect("nonempty input") = 4.0;
            let input = tensor(&[batches, 4, 3], &values).t_nd();
            let expected = tensor(&[2, 3], &[0.0, 0.0, 0.0, (batches - 1) as f64, 2.0, 3.0]);
            (input, [expected])
        },
        |input, backend| [nonzero(input, backend).expect("nonzero coordinates")],
    );
}

#[test]
fn sort_allocations() {
    budget(
        |batches| {
            let mut data = Vec::new();
            for base in 0..4 * batches {
                data.extend([2, 1, 2].map(|entry| (4 * base + entry) as f64));
            }
            let input = tensor(&[batches, 4, 3], &data).t_nd();
            let values = grid(batches, |batch, row, col| {
                (4 * (4 * batch + col) + [1, 2, 2][row]) as f64
            });
            let indices = grid(batches, |_, row, _| [1.0, 0.0, 2.0][row]);
            let shape = [batches, 3, 4];
            (input, [tensor(&shape, &values), tensor(&shape, &indices)])
        },
        |input, backend| {
            let (values, indices) = sort(input, 1, false, backend).expect("stable sort");
            [values, indices]
        },
    );
}

#[test]
fn masked_fill_allocations() {
    budget(
        |batches| {
            let shape = [batches, 3, 4];
            let mask_values = grid(batches, |_, row, _| if row == 1 { 1.0 } else { 0.0 });
            let mask = tensor(&shape, &mask_values);
            let expected = grid(batches, |batch, row, col| {
                if row == 1 {
                    -7.0
                } else {
                    value(batch, row, col)
                }
            });
            ((strided(batches), mask), [tensor(&shape, &expected)])
        },
        |(input, mask), backend| [masked_fill(input, mask, -7.0, backend).expect("masked fill")],
    );
}

#[test]
fn extreme_triangular_offsets() {
    trace(|| {
        let (input, full, zeros, backend) = info_span!("arrange").in_scope(|| {
            let shape = [2, 3, 4];
            (
                strided(2),
                tensor(&shape, &grid(2, value)),
                tensor(&shape, &[0.0; 24]),
                SequentialBackend::new(),
            )
        });
        for (offset, lower, upper) in [(isize::MAX, &full, &zeros), (isize::MIN, &zeros, &full)] {
            let (actual_lower, actual_upper) = info_span!("act", offset).in_scope(|| {
                (
                    tril(&input, offset, &backend).expect("lower triangle"),
                    triu(&input, offset, &backend).expect("upper triangle"),
                )
            });
            info_span!("assert", offset).in_scope(|| {
                assert_tensor(&actual_lower, lower);
                assert_tensor(&actual_upper, upper);
            });
        }
    });
}

#[test]
fn coordinates_cover_empty_scalar_and_heap_rank() {
    trace(|| {
        let (backend, empty, scalar, high_rank) = info_span!("arrange").in_scope(|| {
            (
                SequentialBackend::new(),
                tensor(&[2, 0, 3], &[]),
                tensor(&[], &[7.0]),
                tensor(&[1, 2, 1, 1, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
            )
        });
        let (flipped_empty, scalar_coords, flipped_ranks) = info_span!("act").in_scope(|| {
            (
                flip(&empty, 1, &backend).expect("empty flip"),
                nonzero(&scalar, &backend).expect("scalar coordinates"),
                flip(&high_rank, 1, &backend).expect("rank-five flip"),
            )
        });
        info_span!("assert").in_scope(|| {
            assert_tensor(&flipped_empty, &empty);
            assert_eq!(scalar_coords.shape(), &[1, 0]);
            assert!(scalar_coords.as_slice().is_empty());
            assert_eq!(flipped_ranks.shape(), high_rank.shape());
            assert_eq!(flipped_ranks.as_slice(), &[4.0, 5.0, 6.0, 1.0, 2.0, 3.0]);
        });
    });
}

#[test]
fn broadcast_carries_across_axes_and_repeats_innermost_values() {
    trace(|| {
        let (backend, input, expected, scalar) = info_span!("arrange").in_scope(|| {
            let values = [1.0, 7.0, -3.0, 5.0, -1.0, 2.0, 9.0, -4.0];
            let expected: Vec<_> = (0..64)
                .map(|flat| {
                    // Each coordinate is one bit. Keep axis 0, 2 and 4
                    // and compact them to an index in the source buffer.
                    values[((flat & 32) >> 3) | ((flat & 8) >> 2) | ((flat & 2) >> 1)]
                })
                .collect();
            (
                SequentialBackend::new(),
                tensor(&[2, 1, 2, 1, 2, 1], &values),
                tensor(&[2; 6], &expected),
                tensor(&[], &[-3.0]),
            )
        });
        let (expanded, empty, scalar_copy) = info_span!("act").in_scope(|| {
            (
                broadcast_to(&input, &[2; 6], &backend).expect("six-axis broadcast"),
                broadcast_to(&input, &[2, 0, 2, 1, 2, 1], &backend).expect("empty broadcast"),
                broadcast_to(&scalar, &[], &backend).expect("scalar broadcast"),
            )
        });
        info_span!("assert").in_scope(|| {
            assert_tensor(&expanded, &expected);
            assert_eq!(empty.shape(), &[2, 0, 2, 1, 2, 1]);
            assert!(empty.as_slice().is_empty());
            assert_tensor(&scalar_copy, &scalar);
        });
    });
}
