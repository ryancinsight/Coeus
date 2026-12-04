//! Finite-difference checks for ops the parent module did not yet cover:
//! CTC, dropout, sparse matmul (CSR and COO), `transpose_2d`, `index_put`,
//! `rotate_half`, `linear_interpolation`, and `embedding`.
//!
//! Every check here runs at both `f64` and `f32`.

use super::{tensor, weighted, weighting, GradcheckScalar, Sampler};
use coeus_autograd::{
    atan2, bessel_j0, bessel_j1, ctc_loss, dropout, embedding, gradcheck, hypot, index_put, lgamma,
    linear_interpolation, logsumexp_tracked, pow, pow_tensor, rotate_half, sinc, sparse_matmul,
    sparse_matmul_coo, transpose_2d, Var,
};
use coeus_core::MoiraiBackend;
use coeus_ops::Replicate;
use coeus_tensor::Tensor;

fn transpose_2d_case<T: GradcheckScalar>() {
    let x = tensor::<T>(&[3, 4], 0.11);
    let w = weighting::<T>(&[4, 3]);
    gradcheck(&[x], |v| {
        weighted(
            &transpose_2d(&v[0]).expect("invariant: test operation succeeds"),
            &w,
        )
    })
    .expect("transpose_2d backward must match central differences");
}

#[test]
fn transpose_2d_backward_matches_finite_differences() {
    transpose_2d_case::<f64>();
    transpose_2d_case::<f32>();
}

fn rotate_half_case<T: GradcheckScalar>()
where
    MoiraiBackend: coeus_ops::RotateHalfOps<T>,
{
    // The final extent must be even (`rotate_half`'s own contract); [2, 4]
    // splits each row into two halves of width 2.
    let x = tensor::<T>(&[2, 4], 0.13);
    let w = weighting::<T>(&[2, 4]);
    gradcheck(&[x], |v| {
        weighted(
            &rotate_half(&v[0]).expect("invariant: even final extent satisfies the contract"),
            &w,
        )
    })
    .expect("rotate_half backward must match central differences");
}

#[test]
fn rotate_half_backward_matches_finite_differences() {
    rotate_half_case::<f64>();
    rotate_half_case::<f32>();
}

fn index_put_case<T: GradcheckScalar>() {
    // Position 1 is overwritten (not accumulated), so its original gradient
    // path must be cut while `values`' gradient lands there instead; position
    // 3 is untouched and must pass its input gradient straight through.
    let backend = MoiraiBackend::new();
    let x = tensor::<T>(&[4], 0.17);
    let index_values: Vec<T> = [1.0, 2.0]
        .into_iter()
        .map(<T as coeus_core::FloatElement>::from_f64)
        .collect();
    let indices = Var::new(
        Tensor::<T, MoiraiBackend>::from_slice_on([2], &index_values, &backend)
            .expect("invariant: test backend operation succeeds"),
        false,
    )
    .expect("invariant: test backend operation succeeds");
    let values = tensor::<T>(&[2], 0.19);
    let w = weighting::<T>(&[4]);
    gradcheck(&[x, values], |v| {
        weighted(
            &index_put(&v[0], &indices, &v[1], false).expect("invariant: test operation succeeds"),
            &w,
        )
    })
    .expect("index_put backward must match central differences");
}

#[test]
fn index_put_backward_matches_finite_differences() {
    index_put_case::<f64>();
    index_put_case::<f32>();
}

fn dropout_case<T: GradcheckScalar>() {
    // `dropout`'s mask is a deterministic function of `seed` alone (a fresh
    // `Xorshift64::new(seed)` every call), so gradcheck's repeated forward
    // evaluations see the same mask and the finite difference is well posed —
    // an RNG that carried state across calls would make the forward
    // non-reproducible and the comparison meaningless.
    let x = tensor::<T>(&[8], 0.23);
    let w = weighting::<T>(&[8]);
    gradcheck(&[x], |v| {
        weighted(
            &dropout(&v[0], 0.3, true, 7).expect("invariant: test operation succeeds"),
            &w,
        )
    })
    .expect("dropout backward must match central differences");
}

#[test]
fn dropout_backward_matches_finite_differences() {
    dropout_case::<f64>();
    dropout_case::<f32>();
}

fn sparse_matmul_case<T: GradcheckScalar>()
where
    MoiraiBackend: coeus_core::Backend,
{
    // Only the nonzero values are differentiated; the CSR structure (column
    // indices, row offsets) is fixed data, exactly as `x.indices()` is fixed
    // for `index_select` elsewhere in this module.
    let backend = MoiraiBackend::new();
    let a_data: Vec<T> = [1.0, 0.0, 2.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 4.0, 0.0, 5.0]
        .into_iter()
        .map(<T as coeus_core::FloatElement>::from_f64)
        .collect();
    let a_dense = Tensor::<T, MoiraiBackend>::from_slice_on(vec![3, 4], &a_data, &backend)
        .expect("invariant: test backend operation succeeds");
    let csr =
        coeus_ops::dense_to_csr(&a_dense, &backend).expect("invariant: test operation succeeds");
    let a_values = csr.values().clone();
    let col_indices = csr.col_indices().clone();
    let row_offsets = csr.row_offsets().clone();

    let b = tensor::<T>(&[4, 2], 0.29);
    let w = weighting::<T>(&[3, 2]);

    gradcheck(&[a_values, b], |v| {
        weighted(
            &sparse_matmul(
                &v[0],
                &col_indices,
                &row_offsets,
                coeus_core::Shape::from(vec![3, 4]),
                &v[1],
            )
            .expect("invariant: test operation succeeds"),
            &w,
        )
    })
    .expect("sparse_matmul backward must match central differences");
}

#[test]
fn sparse_matmul_backward_matches_finite_differences() {
    sparse_matmul_case::<f64>();
    sparse_matmul_case::<f32>();
}

fn sparse_matmul_coo_case<T: GradcheckScalar>()
where
    MoiraiBackend: coeus_core::Backend,
{
    let backend = MoiraiBackend::new();
    let a_data: Vec<T> = [1.0, 0.0, 2.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 4.0, 0.0, 5.0]
        .into_iter()
        .map(<T as coeus_core::FloatElement>::from_f64)
        .collect();
    let a_dense = Tensor::<T, MoiraiBackend>::from_slice_on(vec![3, 4], &a_data, &backend)
        .expect("invariant: test backend operation succeeds");
    let coo =
        coeus_ops::dense_to_coo(&a_dense, &backend).expect("invariant: test operation succeeds");
    let a_values = coo.values().clone();
    let indices = coo.indices().clone();
    let shape = coo.shape().clone();

    let b = tensor::<T>(&[4, 2], 0.31);
    let w = weighting::<T>(&[3, 2]);

    gradcheck(&[a_values, b], |v| {
        weighted(
            &sparse_matmul_coo(&v[0], &indices, shape.clone(), &v[1])
                .expect("invariant: test operation succeeds"),
            &w,
        )
    })
    .expect("sparse_matmul_coo backward must match central differences");
}

#[test]
fn sparse_matmul_coo_backward_matches_finite_differences() {
    sparse_matmul_coo_case::<f64>();
    sparse_matmul_coo_case::<f32>();
}

fn ctc_case<T: GradcheckScalar>()
where
    MoiraiBackend: coeus_ops::CtcOps<T>,
{
    // log_probs must already be normalized per frame (log_softmax's output),
    // so the check differentiates through a real forward chain rather than a
    // hand-crafted "log-probability" fixture that no forward pass produces.
    use coeus_autograd::log_softmax;

    const FRAMES: usize = 4;
    const BATCH: usize = 1;
    const CLASSES: usize = 3;
    let blank = 0usize;
    let targets = [1usize, 2];
    let input_lengths = [FRAMES];
    let target_lengths = [targets.len()];

    let logits = tensor::<T>(&[FRAMES, BATCH, CLASSES], 0.37);
    let w = weighting::<T>(&[1]);

    gradcheck(&[logits], |v| {
        let log_probs = log_softmax(&v[0], 2).expect("invariant: test operation succeeds");
        let loss = ctc_loss(&log_probs, &targets, &input_lengths, &target_lengths, blank)
            .expect("invariant: valid ctc fixture completes forward");
        weighted(&loss, &w)
    })
    .expect("ctc_loss backward must match central differences");
}

#[test]
fn ctc_backward_matches_finite_differences() {
    ctc_case::<f64>();
    ctc_case::<f32>();
}

fn linear_interpolation_case<T: GradcheckScalar>() {
    // Grid coordinates are chosen away from every integer pixel boundary —
    // `linear_interpolation`'s `Replicate` policy has a kink wherever a
    // coordinate crosses an integer, exactly like `floor` in the shape ops
    // above — so the central difference lands inside one bilinear cell on
    // both sides of the perturbation.
    let backend = MoiraiBackend;
    let image_values: Vec<T> = Sampler::signed(0.41)
        .values(16)
        .into_iter()
        .map(<T as coeus_core::FloatElement>::from_f64)
        .collect();
    let image = Tensor::from_slice_on([1, 1, 4, 4], &image_values, &backend)
        .expect("invariant: test backend operation succeeds");
    let grid_values: Vec<T> = [0.37, 2.63, 1.19, 1.81]
        .into_iter()
        .map(<T as coeus_core::FloatElement>::from_f64)
        .collect();
    let grid = Tensor::from_slice_on([1, 2, 2, 1], &grid_values, &backend)
        .expect("invariant: test backend operation succeeds");
    // Only the image is differentiated here: the grid's own gradient is
    // covered by the analytical checks in `autograd_ops::interpolation`, and
    // gradcheck perturbs every input it is given, so mixing a coordinate
    // input into the same call would let a perturbation cross the kink this
    // fixture was built to avoid.
    let w = weighting::<T>(&[1, 1, 2, 1]);

    gradcheck(&[image], |v| {
        let sampled = linear_interpolation::<T, 2, _, _>(
            &v[0],
            &Var::new(grid.clone(), false).expect("invariant: test backend operation succeeds"),
            Replicate,
        )
        .expect("invariant: valid interpolation fixture completes forward");
        weighted(&sampled, &w)
    })
    .expect("linear_interpolation backward must match central differences");
}

#[test]
fn linear_interpolation_backward_matches_finite_differences() {
    linear_interpolation_case::<f64>();
    linear_interpolation_case::<f32>();
}

fn embedding_case<T: GradcheckScalar>() {
    // Row 0 is selected twice, so its gradient must scatter-add both
    // upstream contributions; rows 1 and 3 are never selected and must keep
    // a zero gradient — the same accumulation/omission pair the gather
    // cases in `core_ops` pin down for index reads. The padding variant is
    // deliberately not checked here: forward ignores `padding_idx` while
    // backward forces that row's gradient to zero, a projected-gradient
    // semantics no finite difference of the forward can reproduce.
    let backend = MoiraiBackend::new();
    let weight = tensor::<T>(&[5, 3], 0.43);
    let indices = Tensor::<i32, MoiraiBackend>::from_slice_on([4], &[0, 2, 0, 4], &backend)
        .expect("invariant: test backend operation succeeds");
    let w = weighting::<T>(&[4, 3]);

    gradcheck(&[weight], |v| {
        weighted(
            &embedding(&v[0], &indices).expect("invariant: test backend operation succeeds"),
            &w,
        )
    })
    .expect("embedding backward must match central differences");
}

#[test]
fn embedding_backward_matches_finite_differences() {
    embedding_case::<f64>();
    embedding_case::<f32>();
}

fn hypot_case<T: GradcheckScalar>() {
    // Both operands stay away from the joint origin: `hypot` has a conical
    // singularity at (0, 0) where no finite difference converges.
    let a = tensor::<T>(&[4], 0.47);
    let b = tensor::<T>(&[4], 0.53);
    let w = weighting::<T>(&[4]);
    gradcheck(&[a, b], |v| {
        weighted(
            &hypot(&v[0], &v[1]).expect("invariant: test operation succeeds"),
            &w,
        )
    })
    .expect("hypot backward must match central differences");
}

#[test]
fn hypot_backward_matches_finite_differences() {
    hypot_case::<f64>();
    hypot_case::<f32>();
}

fn atan2_case<T: GradcheckScalar>() {
    // The (0, 0) input is undefined (`NaN` forward); the sampler offsets keep
    // every lane in a smooth quadrant.
    let y = tensor::<T>(&[4], 0.59);
    let x = tensor::<T>(&[4], 0.61);
    let w = weighting::<T>(&[4]);
    gradcheck(&[y, x], |v| {
        weighted(
            &atan2(&v[0], &v[1]).expect("invariant: test operation succeeds"),
            &w,
        )
    })
    .expect("atan2 backward must match central differences");
}

#[test]
fn atan2_backward_matches_finite_differences() {
    atan2_case::<f64>();
    atan2_case::<f32>();
}

fn pow_tensor_case<T: GradcheckScalar>() {
    // Positive bases only: a negative base with a fractional exponent is NaN
    // forward, and no finite difference converges there.
    let base = Sampler::positive(1.67).tensor::<T>(&[4]);
    let exponent = Sampler::positive(0.71).tensor::<T>(&[4]);
    let w = weighting::<T>(&[4]);
    gradcheck(&[base, exponent], |v| {
        weighted(
            &pow_tensor(&v[0], &v[1]).expect("invariant: test operation succeeds"),
            &w,
        )
    })
    .expect("pow_tensor backward must match central differences");
}

#[test]
fn pow_tensor_backward_matches_finite_differences() {
    pow_tensor_case::<f64>();
    pow_tensor_case::<f32>();
}

fn pow_scalar_case<T: GradcheckScalar>() {
    // Scalar exponents, one per branch: positive integer (k=3), negative
    // integer (k=-2, the sign-preserving branch whose backward carried a
    // flipped sign until the physical `recip` test caught it), and a
    // fractional exponent (the ln/exp composition path). Positive bases
    // only: negative bases go NaN/lane-dependent on the fractional path.
    for exp in [3.0, -2.0, 0.5] {
        let x = Sampler::positive(0.41).tensor::<T>(&[4]);
        let w = weighting::<T>(&[4]);
        gradcheck(&[x], |v| {
            weighted(
                &pow(&v[0], exp).expect("invariant: test operation succeeds"),
                &w,
            )
        })
        .expect("pow backward must match central differences");
    }
}

#[test]
fn pow_scalar_backward_matches_finite_differences() {
    pow_scalar_case::<f64>();
    pow_scalar_case::<f32>();
}

fn sinc_case<T: GradcheckScalar>() {
    // Positive inputs only: the removable singularity is at the origin and
    // the signed sampler straddles it, so the central difference would
    // straddle a patched point. The patch itself is pinned by the unit test
    // in `coeus-ops`.
    let x = Sampler::positive(0.73).tensor::<T>(&[4]);
    let w = weighting::<T>(&[4]);
    gradcheck(&[x], |v| {
        weighted(
            &sinc(&v[0]).expect("invariant: test operation succeeds"),
            &w,
        )
    })
    .expect("sinc backward must match central differences");
}

#[test]
fn sinc_backward_matches_finite_differences() {
    sinc_case::<f64>();
    sinc_case::<f32>();
}

fn lgamma_case<T: GradcheckScalar>() {
    // Positive inputs only: non-positive integers are poles of `lgamma`
    // where the forward is infinite and no difference converges.
    let x = Sampler::positive(1.79).tensor::<T>(&[4]);
    let w = weighting::<T>(&[4]);
    gradcheck(&[x], |v| {
        weighted(
            &lgamma(&v[0]).expect("invariant: test operation succeeds"),
            &w,
        )
    })
    .expect("lgamma backward must match central differences");
}

#[test]
fn lgamma_backward_matches_finite_differences() {
    lgamma_case::<f64>();
    lgamma_case::<f32>();
}

fn logsumexp_tracked_case<T: GradcheckScalar>() {
    let x = tensor::<T>(&[2, 3], 0.83);
    let w = weighting::<T>(&[1]);
    gradcheck(&[x], |v| {
        weighted(
            &logsumexp_tracked(&v[0]).expect("invariant: test operation succeeds"),
            &w,
        )
    })
    .expect("logsumexp_tracked backward must match central differences");
}

#[test]
fn logsumexp_tracked_backward_matches_finite_differences() {
    logsumexp_tracked_case::<f64>();
    logsumexp_tracked_case::<f32>();
}

fn bessel_j0_case<T: GradcheckScalar + eunomia::RealField>() {
    // J₀ is entire, so the signed sampler is safe everywhere.
    let x = tensor::<T>(&[4], 0.89);
    let w = weighting::<T>(&[4]);
    gradcheck(&[x], |v| {
        weighted(
            &bessel_j0(&v[0]).expect("invariant: test operation succeeds"),
            &w,
        )
    })
    .expect("bessel_j0 backward must match central differences");
}

#[test]
fn bessel_j0_backward_matches_finite_differences() {
    bessel_j0_case::<f64>();
    bessel_j0_case::<f32>();
}

fn bessel_j1_case<T: GradcheckScalar + eunomia::RealField>() {
    // Positive inputs only: the analytic slope at the origin is patched to
    // exactly 1/2, and the central difference straddling the patched point
    // would compare against the unpatched quotient form.
    let x = Sampler::positive(0.97).tensor::<T>(&[4]);
    let w = weighting::<T>(&[4]);
    gradcheck(&[x], |v| {
        weighted(
            &bessel_j1(&v[0]).expect("invariant: test operation succeeds"),
            &w,
        )
    })
    .expect("bessel_j1 backward must match central differences");
}

#[test]
fn bessel_j1_backward_matches_finite_differences() {
    bessel_j1_case::<f64>();
    bessel_j1_case::<f32>();
}
