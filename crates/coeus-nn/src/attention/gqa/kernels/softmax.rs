use coeus_autograd::Var;
use coeus_core::{Float, FloatElement};
use coeus_tensor::Tensor;

pub(in super::super) fn overflow_safe_max_on_device<
    T: Float + FloatElement + coeus_cpu::RealScalar,
    B: coeus_ops::BackendOps<T> + coeus_ops::CatOps<T> + Default,
>(
    a: &Tensor<T, B>,
    b: &Tensor<T, B>,
    backend: &B,
) -> Result<Tensor<T, B>, B::Error>
where
    B::Error: From<coeus_core::BackendError>,
{
    if std::mem::size_of::<T>() == 2 {
        let last_dim = a.ndim().saturating_sub(1);
        let stacked = coeus_ops::cat_on_device(&[a, b], last_dim)?;
        coeus_ops::max_axis(&stacked, last_dim, backend)
    } else {
        coeus_ops::maximum(a, b, backend)
    }
}

/// Pure on-device 2-segment online softmax attention merge for unmasked
/// single-token decode (all finite scores, zero host synchronization).
pub(in super::super) fn two_segment_online_softmax_unmasked<
    T: Float + FloatElement + coeus_cpu::RealScalar,
    B: coeus_ops::BackendOps<T> + coeus_ops::CatOps<T> + Default,
>(
    s1: &Tensor<T, B>,
    v1: &Tensor<T, B>,
    s2: &Tensor<T, B>,
    v2: &Tensor<T, B>,
    backend: &B,
) -> Result<Tensor<T, B>, B::Error>
where
    B::Error: From<coeus_core::BackendError>,
{
    let m1 = coeus_ops::max_axis(s1, 2, backend)?;
    let m2 = coeus_ops::max_axis(s2, 2, backend)?;
    let m_max = overflow_safe_max_on_device(&m1, &m2, backend)?;
    let p1 = coeus_ops::exp(&coeus_ops::sub(s1, &m_max, backend)?, backend)?;
    let p2 = coeus_ops::exp(&coeus_ops::sub(s2, &m_max, backend)?, backend)?;
    let l1 = coeus_ops::sum_axis(&p1, 2, backend)?;
    let l2 = coeus_ops::sum_axis(&p2, 2, backend)?;
    let o1 = coeus_ops::matmul(&p1, v1, backend)?;
    let o2 = coeus_ops::matmul(&p2, v2, backend)?;
    let num = coeus_ops::add(&o1, &o2, backend)?;
    let denom = coeus_ops::add(&l1, &l2, backend)?;
    coeus_ops::div(&num, &denom, backend)
}

/// Repeat key/value heads `n_rep` times along axis 1 (`[B, n_kv, S, D] -> [B, n_kv * n_rep, S, D]`)
/// using purely tracked, backend-generic reshape + broadcast-add operations.

pub(in super::super) fn two_segment_online_softmax_attention<
    T: Float + FloatElement + coeus_cpu::RealScalar,
    B: coeus_ops::BackendOps<T> + Default,
>(
    s1: &Var<T, B>,
    v1: &Var<T, B>,
    s2: &Var<T, B>,
    v2: &Var<T, B>,
    backend: &B,
) -> Result<Var<T, B>, B::Error> {
    let m1 = coeus_ops::max_axis(&s1.tensor, 2, backend)?;
    let m2 = coeus_ops::max_axis(&s2.tensor, 2, backend)?;
    let rows = m1.shape()[0];
    let cols = m1.shape()[1];
    let total = rows * cols;
    let m1_h = m1.host_cow_on(backend)?;
    let m2_h = m2.host_cow_on(backend)?;

    let mut m1_safe = Vec::with_capacity(total);
    let mut m2_safe = Vec::with_capacity(total);
    let mut w1_vals = Vec::with_capacity(total);
    let mut w2_vals = Vec::with_capacity(total);
    let mut any_zero_denom = false;

    for i in 0..total {
        let a = coeus_core::NumericElement::to_f64(m1_h[i]);
        let b = coeus_core::NumericElement::to_f64(m2_h[i]);
        let a_ok = a != f64::NEG_INFINITY && !a.is_nan();
        let b_ok = b != f64::NEG_INFINITY && !b.is_nan();
        if a.is_nan() || b.is_nan() {
            m1_safe.push(T::ZERO);
            m2_safe.push(T::ZERO);
            w1_vals.push(<T as FloatElement>::from_f64(f64::NAN));
            w2_vals.push(<T as FloatElement>::from_f64(f64::NAN));
        } else if !a_ok && !b_ok {
            m1_safe.push(T::ZERO);
            m2_safe.push(T::ZERO);
            w1_vals.push(T::ZERO);
            w2_vals.push(T::ZERO);
            any_zero_denom = true;
        } else if a_ok && !b_ok {
            m1_safe.push(m1_h[i]);
            m2_safe.push(T::ZERO);
            w1_vals.push(T::ONE);
            w2_vals.push(T::ZERO);
        } else if !a_ok && b_ok {
            m1_safe.push(T::ZERO);
            m2_safe.push(m2_h[i]);
            w1_vals.push(T::ZERO);
            w2_vals.push(T::ONE);
        } else {
            let m_max = a.max(b);
            m1_safe.push(m1_h[i]);
            m2_safe.push(m2_h[i]);
            w1_vals.push(<T as FloatElement>::from_f64((a - m_max).exp()));
            w2_vals.push(<T as FloatElement>::from_f64((b - m_max).exp()));
        }
    }

    let m1_var = Var::new(
        Tensor::from_slice_on([rows, cols, 1], &m1_safe, backend)?,
        false,
    )?;
    let m2_var = Var::new(
        Tensor::from_slice_on([rows, cols, 1], &m2_safe, backend)?,
        false,
    )?;
    let w1_var = Var::new(
        Tensor::from_slice_on([rows, cols, 1], &w1_vals, backend)?,
        false,
    )?;
    let w2_var = Var::new(
        Tensor::from_slice_on([rows, cols, 1], &w2_vals, backend)?,
        false,
    )?;

    let p1 = coeus_autograd::mul(
        &coeus_autograd::exp(&coeus_autograd::sub(s1, &m1_var)?)?,
        &w1_var,
    )?;
    let p2 = coeus_autograd::mul(
        &coeus_autograd::exp(&coeus_autograd::sub(s2, &m2_var)?)?,
        &w2_var,
    )?;
    let l1 = coeus_autograd::sum_axis(&p1, 2)?;
    let l2 = coeus_autograd::sum_axis(&p2, 2)?;
    let o1 = coeus_autograd::matmul(&p1, v1)?;
    let o2 = coeus_autograd::matmul(&p2, v2)?;
    let num = coeus_autograd::add(&o1, &o2)?;
    let mut denom = coeus_autograd::add(&l1, &l2)?;
    if any_zero_denom {
        let eps_fix: Vec<T> = w1_vals
            .iter()
            .zip(w2_vals.iter())
            .map(|(&w1, &w2)| {
                if w1 == T::ZERO && w2 == T::ZERO {
                    T::ONE
                } else {
                    T::ZERO
                }
            })
            .collect();
        let eps_var = Var::new(
            Tensor::from_slice_on([rows, cols, 1], &eps_fix, backend)?,
            false,
        )?;
        denom = coeus_autograd::add(&denom, &eps_var)?;
    }
    coeus_autograd::div(&num, &denom)
}
