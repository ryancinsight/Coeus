//! Native Metal mutation qualification. A dedicated process isolates slab
//! counters from other tests. Readbacks occur outside the timed intervals.
#![cfg(target_os = "macos")]

use coeus_core::ComputeBackend;
use coeus_metal::{metal_device, metal_storage_pool_stats, MetalBackend};
use coeus_tensor::Tensor;
use hephaestus_core::ComputeDevice;
use std::hint::black_box;
use std::time::Instant;

const SAMPLES: usize = 31;

#[test]
#[ignore = "requires a native Metal device and isolated slab counters"]
#[expect(
    clippy::print_stdout,
    reason = "record synchronized Metal measurements in CI"
)]
fn synchronized_snapshot_cost() -> Result<(), Box<dyn std::error::Error>> {
    let backend = MetalBackend::new();
    let device = metal_device()?;
    for len in [1024, 262_144, 1_048_576] {
        let base = Tensor::<f32, MetalBackend>::ones_on([len], &backend)?;
        let mut unique = Tensor::<f32, MetalBackend>::ones_on([len], &backend)?;
        let mut readback = vec![0.0_f32; len];
        let mut warm = base.clone();
        backend.fill_zero(warm.storage_mut()?)?;
        device.synchronize()?;
        drop(warm);

        let before = metal_storage_pool_stats()?;
        let start = Instant::now();
        for _ in 0..10_000 {
            let snapshot = black_box(base.clone());
            snapshot.validate_snapshot("metal save")?;
        }
        let save_ns = start.elapsed().as_nanos() / 10_000;
        let after = metal_storage_pool_stats()?;
        assert_eq!((before.hits, before.misses), (after.hits, after.misses));

        let mut timings = [[0_u128; SAMPLES]; 2];
        let mut reused = 0;
        let [unique_ns, shared_ns] = &mut timings;
        for (sample, (u, s)) in unique_ns.iter_mut().zip(shared_ns).enumerate() {
            // Alternate order to reduce sensitivity to changing device load.
            let mut trials = [(false, u), (true, s)];
            if sample % 2 == 0 {
                trials.reverse();
            }
            for (shared, elapsed) in trials {
                let mut detached;
                let writer = if shared {
                    detached = base.clone();
                    &mut detached
                } else {
                    &mut unique
                };
                let id = writer.storage().allocation_id();
                let saved = writer.storage_version();
                let retained = base.clone();
                let pool = metal_storage_pool_stats()?;
                let start = Instant::now();
                backend.fill_zero(writer.storage_mut()?)?;
                device.synchronize()?;
                *elapsed = start.elapsed().as_nanos();
                let now = metal_storage_pool_stats()?;
                let hits = now.hits - pool.hits;
                let misses = now.misses - pool.misses;
                assert_eq!(hits + misses, u64::from(shared), "unexpected slab request");
                reused += hits;
                assert_eq!(writer.storage().allocation_id() != id, shared);
                assert!(writer.storage_version() > saved);
                assert_eq!(retained.validate_snapshot("metal clear").is_err(), shared);
                assert!(!writer.shares_storage_with(&retained));
                backend.copy_to_host(writer.storage(), &mut readback)?;
                assert!(readback.iter().all(|&x| x == 0.0));
            }
        }
        backend.copy_to_host(base.storage(), &mut readback)?;
        assert!(readback.iter().all(|&x| x == 1.0));
        for row in &mut timings {
            row.sort_unstable();
        }
        let stats = metal_storage_pool_stats()?;
        assert_eq!(
            reused, SAMPLES as u64,
            "warm shared writes should reuse the slab"
        );
        assert_eq!(
            stats.pooled_bytes, before.pooled_bytes,
            "idle pool grew after warmup"
        );
        println!(
            "Metal bytes={} samples={SAMPLES} save_validate_ns={save_ns} unique_clear_median_ns={} shared_clear_median_ns={} unique_slab_requests=0 shared_slab_requests={SAMPLES} shared_reused={reused} pooled_bytes={} peak_pooled_bytes={}",
            len * size_of::<f32>(), timings[0][SAMPLES / 2], timings[1][SAMPLES / 2],
            stats.pooled_bytes, stats.peak_bytes
        );
    }
    Ok(())
}
