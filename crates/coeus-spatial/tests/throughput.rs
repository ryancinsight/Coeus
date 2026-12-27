//! Reproduce with cargo test --release -p coeus-spatial --test throughput -- --ignored --nocapture
use coeus_spatial::morphology::{Operation, Plan, Samples};
use std::{hint::black_box, io::Write, time::Instant};

// A direct reference evaluates each candidate at its own checked coordinates.
fn direct(volume: &[f32], out: &mut [f32], n: usize) {
    for (i, value) in out.iter_mut().enumerate() {
        let (z, y, x) = (i / n / n, i / n % n, i % n);
        let mut peak = f32::NEG_INFINITY;
        for dz in -1..=1 {
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let point = [
                        z.checked_add_signed(dz),
                        y.checked_add_signed(dy),
                        x.checked_add_signed(dx),
                    ];
                    let candidate = match point {
                        [Some(a), Some(b), Some(c)] if a < n && b < n && c < n => {
                            volume[(a * n + b) * n + c]
                        }
                        _ => 0.,
                    };
                    peak = peak.max(candidate);
                }
            }
        }
        *value = peak;
    }
}

#[test]
#[ignore = "paired release timings on one idle runner"]
fn grayscale_dilation() {
    let n = 64;
    let input: Vec<_> = (0..n * n * n)
        .map(|i| (i * 173 % 241) as f32 - 120.)
        .collect();
    let plan = Plan::new([n; 3], [3; 3], &[true; 27], [1; 3]).expect("footprint");
    let mut reference = vec![0.; input.len()];
    let mut actual = reference.clone();
    let run = |out: &mut [f32]| {
        plan.apply_into(
            &input,
            Operation::Dilate,
            Samples::Constant(0.),
            out,
            &mut [],
        )
        .expect("valid volume")
    };
    direct(&input, &mut reference, n);
    run(&mut actual);
    assert_eq!(reference, actual);
    let mut samples = [[0.; 9]; 2];
    let [planned, scalar] = &mut samples;
    for (r, (fast, slow)) in planned.iter_mut().zip(scalar).enumerate() {
        for method in [r % 2, 1 - r % 2] {
            let start = Instant::now();
            if method == 0 {
                run(black_box(&mut actual));
                *fast = start.elapsed().as_secs_f64();
            } else {
                direct(&input, black_box(&mut reference), n);
                *slow = start.elapsed().as_secs_f64();
            }
        }
    }
    for series in &mut samples {
        series.sort_by(f64::total_cmp);
    }
    writeln!(
        std::io::stdout().lock(),
        "seconds [planned, direct] {samples:?}"
    )
    .expect("timing");
    assert_eq!(reference, actual);
    assert!(
        samples[0][4] < samples[1][4],
        "planned dilation lost its throughput advantage"
    );
}
