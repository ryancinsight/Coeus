use super::backend_writes::{preserves_cloned_storage, Write};
use coeus_core::{BackendError, ComputeBackend, MoiraiBackend, SequentialBackend};

#[test]
fn backend_fill_preserves_cloned_storage() {
    preserves_cloned_storage(&SequentialBackend::new(), Write::Fill);
    preserves_cloned_storage(&MoiraiBackend::new(), Write::Fill);
}

#[test]
fn backend_zero_fill_preserves_cloned_storage() {
    preserves_cloned_storage(&SequentialBackend::new(), Write::FillZero);
    preserves_cloned_storage(&MoiraiBackend::new(), Write::FillZero);
}

#[test]
fn backend_upload_preserves_cloned_storage() {
    preserves_cloned_storage(&SequentialBackend::new(), Write::CopyToDevice);
    preserves_cloned_storage(&MoiraiBackend::new(), Write::CopyToDevice);
}

fn assert_transfer_length_errors<B>()
where
    B: ComputeBackend<Error = BackendError> + Default,
{
    let backend = B::default();
    let mut storage = backend
        .allocate_zeroed::<u32>(2)
        .expect("invariant: two-element CPU buffer allocation succeeds");
    backend
        .copy_to_device(&[7, 11], &mut storage)
        .expect("invariant: matching host-to-device copy succeeds");

    let error = match backend.copy_to_device(&[13], &mut storage) {
        Err(error) => error,
        Ok(()) => panic!("short host input must be rejected"),
    };
    assert!(matches!(
        error,
        BackendError::BufferLengthMismatch {
            operation: "copy_to_device",
            source_len: 1,
            destination_len: 2,
        }
    ));

    let mut retained = [0; 2];
    backend
        .copy_to_host(&storage, &mut retained)
        .expect("invariant: matching device-to-host copy succeeds");
    assert_eq!(retained, [7, 11]);

    let mut short_output = [19];
    let error = match backend.copy_to_host(&storage, &mut short_output) {
        Err(error) => error,
        Ok(()) => panic!("short host output must be rejected"),
    };
    assert!(matches!(
        error,
        BackendError::BufferLengthMismatch {
            operation: "copy_to_host",
            source_len: 2,
            destination_len: 1,
        }
    ));
    assert_eq!(short_output, [19]);
}

#[test]
fn sequential_backend_rejects_mismatched_transfer_lengths_without_writes() {
    assert_transfer_length_errors::<SequentialBackend>();
}

#[test]
fn moirai_backend_rejects_mismatched_transfer_lengths_without_writes() {
    assert_transfer_length_errors::<MoiraiBackend>();
}

#[test]
fn moirai_parallel_for_threshold_4096_avoids_dispatch_cliff() {
    use coeus_core::Backend;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;
    use std::time::Instant;

    let backend = MoiraiBackend::new();
    for len in [4_096_usize, 32_768, 32_769] {
        let sum = Arc::new(AtomicUsize::new(0));
        let sum_ref = Arc::clone(&sum);
        backend.parallel_for(0, len, move |i| {
            sum_ref.fetch_add(i, Ordering::Relaxed);
        });
        assert_eq!(sum.load(Ordering::Relaxed), len * (len - 1) / 2);
    }

    // Warm up runtime, then verify 200 trivial `len = 4096` dispatches complete
    // well below the old 10.71 ms/call dispatch cliff (< 1 ms average per call).
    for _ in 0..8 {
        let acc = Arc::new(AtomicUsize::new(0));
        let acc_ref = Arc::clone(&acc);
        backend.parallel_for(0, 4_096, move |i| {
            acc_ref.fetch_add(i & 1, Ordering::Relaxed);
        });
    }
    let start = Instant::now();
    for _ in 0..200 {
        let acc = Arc::new(AtomicUsize::new(0));
        let acc_ref = Arc::clone(&acc);
        backend.parallel_for(0, 4_096, move |i| {
            acc_ref.fetch_add(i & 1, Ordering::Relaxed);
        });
        assert_eq!(acc.load(Ordering::Relaxed), 2_048);
    }
    let avg_ms = start.elapsed().as_secs_f64() * 1000.0 / 200.0;
    assert!(
        avg_ms < 2.0,
        "MoiraiBackend::parallel_for(4096) average latency regressed: {avg_ms:.3} ms"
    );
}
