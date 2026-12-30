//! Isolate a complete CPU tape and measure peak process RSS with GNU time.
//! Forward includes output creation. Backward includes tape traversal and
//! gradient accumulation. Exclude input creation, gradient resets and refresh.
use coeus_autograd::{
    message::{Messages, Path},
    Var,
};
use coeus_tensor::Tensor;
use std::{error::Error, hint::black_box, sync::Arc, time::Instant};

fn main() -> Result<(), Box<dyn Error>> {
    const N: usize = 65_536;
    const U: usize = 64;
    const ROWS: usize = N / 16;
    let send: Vec<_> = (0..N).map(|e| e * 37 % ROWS).collect();
    let recv: Vec<_> = (0..N).map(|e| e / 16).collect();
    let mut plan = Arc::new(Messages::<f32>::new(
        [ROWS, ROWS],
        N,
        [1; 4],
        U,
        vec![Path {
            segments: [0; 3],
            target: 0,
            coefficient: 0.75,
        }],
    )?);
    let leaf = |rows, value| {
        Var::<f32>::new(
            Tensor::from_slice([rows, 1, U], &vec![value; rows * U])?,
            true,
        )
    };
    let x = leaf(ROWS, 2.)?;
    let y = leaf(N, 3.)?;
    let w = leaf(N, 4.)?;
    let seed = Tensor::from_slice([ROWS, 1, U], &vec![1f32; ROWS * U])?;
    let mut forward = [0; 9];
    let mut backward = [0; 9];
    for rep in 0..=9 {
        Arc::get_mut(&mut plan)
            .expect("previous tape dropped")
            .refresh(&send, &recv)?;
        for arg in [&x, &y, &w] {
            arg.zero_grad()?;
        }
        let t = Instant::now();
        let out = plan.apply(&x, &y, &w)?;
        let f = t.elapsed().as_nanos();
        let t = Instant::now();
        out.backward_with_seed(seed.clone())?;
        let b = t.elapsed().as_nanos();
        black_box(&out);
        if rep > 0 {
            forward[rep - 1] = f;
            backward[rep - 1] = b;
        }
        assert!(out.tensor.as_slice().iter().all(|&v| v == 288.));
        for (arg, expected) in [(&x, 144.), (&y, 6.), (&w, 4.5)] {
            assert!(arg
                .grad()
                .expect("tracked leaf")
                .as_slice()
                .iter()
                .all(|&v| v == expected));
        }
    }
    forward.sort();
    backward.sort();
    println!("edges={N} lanes={U} forward_ns={forward:?} backward_ns={backward:?}");
    println!(
        "forward_median_ns={} backward_median_ns={}",
        forward[4], backward[4]
    );
    Ok(())
}
