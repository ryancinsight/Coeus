use mnemosyne::counting::{CountingAllocator, measure};
use std::{alloc::System, hint::black_box, io::Write, time::Instant};

#[global_allocator]
static ALLOCATOR: CountingAllocator<System> = CountingAllocator::new(System);

use tyche_core::{Counter, Seed, SplitMix64, UserDomain};
type Stream<const D: u64> = Counter<UserDomain<D>, SplitMix64>;

fn run(seed: Seed, out: &mut [[u64; 5]]) {
    for (i, slot) in out.iter_mut().enumerate() {
        let draw = i as u64;
        *slot = [
            Stream::<{ u64::from_le_bytes(*b"cudrop01") }>::unit::<f64>(seed, 0, draw).to_bits(),
            Stream::<{ u64::from_le_bytes(*b"cureply1") }>::word(seed, 13, draw),
            Stream::<{ u64::from_le_bytes(*b"culmsmp1") }>::unit::<f64>(seed, 17, draw).to_bits(),
            Stream::<{ u64::from_le_bytes(*b"cnnrout1") }>::unit::<f64>(seed, 19, draw).to_bits(),
            Stream::<{ u64::from_le_bytes(*b"cnnmoe01") }>::unit::<f64>(seed, 0, draw).to_bits(),
        ];
    }
}

fn main() {
    let mut out = vec![[0; 5]; 262_147];
    let sample = std::env::args().nth(1).is_some();
    if sample {
        let mut stdout = std::io::BufWriter::new(std::io::stdout().lock());
        for key in [0, 42, u64::MAX] {
            run(Seed::new(key), &mut out);
            for x in out.iter().flatten() {
                stdout.write_all(&x.to_le_bytes()).unwrap();
            }
        }
        return;
    }
    run(Seed::new(1), black_box(&mut out));
    let (elapsed, counts) = measure(|| {
        let start = Instant::now();
        for key in 2..10 {
            run(Seed::new(key), black_box(&mut out));
            black_box(&out);
        }
        start.elapsed()
    });
    assert_eq!(counts.allocations + counts.reallocations, 0);
    println!(
        "{} {} {} {}",
        elapsed.as_nanos(),
        counts.allocations,
        counts.reallocations,
        counts.bytes_allocated
    );
}
