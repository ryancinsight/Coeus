#![expect(clippy::unwrap_used, reason = "test fixtures and checked results")]

use coeus_autograd::{index_select, Var};
use coeus_core::SequentialBackend;
use coeus_tensor::Tensor;
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::time::Instant;
use tracing::{info, info_span};
use tracing_subscriber::fmt::format::FmtSpan;

type CpuVar = Var<f64, SequentialBackend>;
type CpuTensor = Tensor<f64, SequentialBackend>;

#[derive(Clone, Copy, Default)]
struct AllocationCount {
    calls: usize,
    bytes: usize,
}

thread_local! {
    static ALLOCATIONS: Cell<Option<AllocationCount>> = const { Cell::new(None) };
}

struct CountingAllocator;

fn record(bytes: usize) {
    let _ = ALLOCATIONS.try_with(|allocations| {
        if let Some(mut count) = allocations.get() {
            count.calls += 1;
            count.bytes += bytes;
            allocations.set(Some(count));
        }
    });
}

// SAFETY: every request is forwarded to System with the same pointer and
// layout. The thread-local counter holds only integers and does not allocate.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record(layout.size());
        // SAFETY: the caller supplies System's required layout.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record(layout.size());
        // SAFETY: the caller supplies System's required layout.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        record(size);
        // SAFETY: the caller supplies the original System allocation and layout.
        unsafe { System.realloc(ptr, layout, size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: the caller supplies the original System allocation and layout.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

fn trace() -> tracing::subscriber::DefaultGuard {
    tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_test_writer()
            .with_span_events(FmtSpan::FULL)
            .finish(),
    )
}

#[test]
fn repeated_indices_on_middle_axis_match_strided_cotangent() {
    let _trace = trace();
    let (input, index, seed) = info_span!("arrange").in_scope(|| {
        let input = CpuVar::new(
            CpuTensor::from_slice(
                [2, 3, 2],
                &[1., 2., 3., 4., 5., 6., 7., 8., 9., 10., 11., 12.],
            )
            .unwrap(),
            true,
        )
        .unwrap();
        let index = CpuVar::new(CpuTensor::from_slice([3], &[2., 0., 2.]).unwrap(), false).unwrap();
        let seed = CpuTensor::from_slice(
            [2, 2, 3],
            &[1., 2., 3., 4., 5., 6., 7., 8., 9., 10., 11., 12.],
        )
        .unwrap()
        .t_nd();
        (input, index, seed)
    });
    let selected = info_span!("act").in_scope(|| {
        let selected = index_select(&input, 1, &index).unwrap();
        selected.backward_with_seed(seed).unwrap();
        selected
    });
    info_span!("assert").in_scope(|| {
        assert_eq!(
            selected.tensor.as_slice(),
            &[5., 6., 1., 2., 5., 6., 11., 12., 7., 8., 11., 12.]
        );
        assert_eq!(
            input.grad().unwrap().as_slice(),
            &[2., 5., 0., 0., 4., 10., 8., 11., 0., 0., 16., 22.]
        );
    });
}

#[test]
fn repeated_indices_preserve_cotangent_order_and_existing_gradient() {
    let _trace = trace();
    let (input, indices, seed) = info_span!("arrange").in_scope(|| {
        let input = CpuVar::new(CpuTensor::from_slice([2], &[10., 20.]).unwrap(), true).unwrap();
        input.set_grad(CpuTensor::from_slice([2], &[7., 9.]).unwrap());
        let indices =
            CpuVar::new(CpuTensor::from_slice([3], &[1., 1., 1.]).unwrap(), false).unwrap();
        let large = 2.0_f64.powi(54);
        let seed = CpuTensor::from_slice([3], &[large, 1., -large]).unwrap();
        (input, indices, seed)
    });
    info_span!("act").in_scope(|| {
        index_select(&input, 0, &indices)
            .unwrap()
            .backward_with_seed(seed)
            .unwrap();
    });
    info_span!("assert").in_scope(|| {
        assert_eq!(input.grad().unwrap().as_slice(), &[7., 9.]);
    });
}

#[test]
fn empty_selection_and_empty_suffix_have_zero_gradient() {
    let _trace = trace();
    for (shape, indices) in [([2, 3, 2], &[][..]), ([2, 3, 0], &[2., 0.][..])] {
        let (input, indices) = info_span!("arrange").in_scope(|| {
            let input = CpuVar::new(CpuTensor::ones(shape).unwrap(), true).unwrap();
            let indices = CpuVar::new(
                CpuTensor::from_slice([indices.len()], indices).unwrap(),
                false,
            )
            .unwrap();
            (input, indices)
        });
        let selected = info_span!("act").in_scope(|| {
            let out = index_select(&input, 1, &indices).unwrap();
            let seed = CpuTensor::zeros(out.tensor.shape_cloned()).unwrap();
            out.backward_with_seed(seed).unwrap();
            out
        });
        info_span!("assert").in_scope(|| {
            assert_eq!(selected.tensor.numel(), 0);
            let grad = input.grad().unwrap();
            assert_eq!(grad.shape(), shape);
            assert_eq!(grad.as_slice(), vec![0.; grad.numel()]);
        });
    }
}

fn count_adjoint_allocations(selections: usize) -> AllocationCount {
    const REPEATS: usize = 24;
    let (input, output, seed) = info_span!("arrange").in_scope(|| {
        let input = CpuVar::new(CpuTensor::ones([4, 3, 64]).unwrap(), true).unwrap();
        let indices = CpuVar::new(CpuTensor::full([selections], 2.).unwrap(), false).unwrap();
        let output = index_select(&input, 1, &indices).unwrap();
        let seed = CpuTensor::ones([4, selections, 64]).unwrap();
        (input, output, seed)
    });
    let node = output.creator.as_ref().unwrap();
    let grads = [input.grad.clone()];
    node.backward(&seed, &grads).unwrap();
    let count = info_span!("act").in_scope(|| {
        ALLOCATIONS.set(Some(AllocationCount::default()));
        let start = Instant::now();
        for _ in 0..REPEATS {
            node.backward(&seed, &grads).unwrap();
        }
        let count = ALLOCATIONS.replace(None).unwrap();
        let elapsed = start.elapsed();
        info!(
            selections,
            repeats = REPEATS,
            calls = count.calls,
            bytes = count.bytes,
            ?elapsed
        );
        count
    });
    info_span!("assert").in_scope(|| {
        let grad = input.grad().unwrap();
        let expected = ((REPEATS + 1) * selections) as f64;
        for slab in grad.as_slice().chunks_exact(3 * 64) {
            assert_eq!(&slab[..2 * 64], &[0.; 2 * 64]);
            assert_eq!(&slab[2 * 64..], &[expected; 64]);
        }
    });
    count
}

#[test]
fn adjoint_allocation_volume_is_independent_of_selection_length() {
    let _trace = trace();
    let small = count_adjoint_allocations(4);
    let large = count_adjoint_allocations(64);
    info_span!("assert", operation = "allocation_budget").in_scope(|| {
        assert_eq!(small.calls, large.calls);
        assert_eq!(small.bytes, large.bytes);
    });
}

#[test]
fn saving_index_views_and_checking_generations_allocates_nothing() {
    let _trace = trace();
    for length in [4, 65_536] {
        let mut indices = CpuTensor::zeros([length]).unwrap();
        let source = indices.as_slice().as_ptr();
        ALLOCATIONS.set(Some(AllocationCount::default()));
        for _ in 0..256 {
            let saved = std::hint::black_box(indices.clone());
            assert!(saved.shares_storage_with(&indices));
            saved.validate_snapshot("index_select").unwrap();
            drop(saved);
            indices.set_flat(0, 1.).unwrap();
        }
        let count = ALLOCATIONS.replace(None).unwrap();
        assert_eq!((count.calls, count.bytes), (0, 0));
        assert_eq!(indices.as_slice().as_ptr(), source);
        let saved = indices.clone();
        indices.set_flat(0, 2.).unwrap();
        let detached = indices.as_slice().as_ptr();
        assert_ne!(detached, source);
        assert!(saved.validate_snapshot("index_select").is_err());
        indices.set_flat(1, 3.).unwrap();
        assert_eq!(indices.as_slice().as_ptr(), detached);
    }
}
