use super::provider::{MatmulBackend, MatmulProvider};
use crate::error::HephaestusBackendError;
use crate::layout::{ranked, ranked_exact};
use crate::{HephaestusBackend, HephaestusProvider};
use coeus_core::{Layout, Scalar, Storage, StorageMut};
use hephaestus_core::{ComputeDevice, DenseProductOps, StridedView};

const MATMUL: &str = "matmul";
const BATCHED_MATMUL: &str = "batched_matmul";

fn zero_k_zero_output<B, T>(
    operation: &'static str,
    device: &B::Device,
    out_buf: &mut B::DeviceBuffer<T>,
    out_layout: &Layout,
    zero_full: impl FnOnce(&mut B::DeviceBuffer<T>) -> Option<Result<(), B::Error>>,
) -> Result<(), B::Error>
where
    B: MatmulBackend<T>,
    T: Scalar + leto_ops::Scalar,
{
    let numel = out_layout.numel();
    if numel == 0 {
        return Ok(());
    }
    let buf_len = Storage::len(out_buf);
    if out_layout.is_contiguous() && out_layout.offset() == 0 && buf_len == numel {
        if let Some(res) = zero_full(out_buf) {
            return res;
        }
        let zeros = vec![T::ZERO; numel];
        return device
            .write_buffer(B::buffer(out_buf), &zeros)
            .map_err(|source| B::dispatch_error(operation, source));
    }
    // Preserve elements outside a non-compact or offset output view without
    // triggering `NaN * 0.0` hazards on uninitialized pooled storage.
    let mut host = vec![T::ZERO; buf_len];
    device
        .download(B::buffer(out_buf), &mut host)
        .map_err(|source| B::dispatch_error(operation, source))?;
    let mut index = vec![0usize; out_layout.ndim()];
    for _ in 0..numel {
        let mut flat = out_layout.offset();
        for (&idx, &stride) in index.iter().zip(out_layout.strides()) {
            flat += idx * stride;
        }
        host[flat] = T::ZERO;
        for axis in (0..out_layout.ndim()).rev() {
            index[axis] += 1;
            if index[axis] < out_layout.shape()[axis] {
                break;
            }
            index[axis] = 0;
        }
    }
    device
        .write_buffer(B::buffer(out_buf), &host)
        .map_err(|source| B::dispatch_error(operation, source))
}

fn matmul_impl<B, T>(
    a: &B::DeviceBuffer<T>,
    a_layout: &Layout,
    b: &B::DeviceBuffer<T>,
    b_layout: &Layout,
    c: &mut B::DeviceBuffer<T>,
    c_layout: &Layout,
    zero_full: impl FnOnce(&B::Device, &mut B::DeviceBuffer<T>) -> Option<Result<(), B::Error>>,
) -> Result<(), B::Error>
where
    B: MatmulBackend<T>,
    T: Scalar + leto_ops::Scalar,
{
    let lhs = ranked::<2>(MATMUL, a_layout)?;
    let rhs = ranked::<2>(MATMUL, b_layout)?;
    let out = ranked::<2>(MATMUL, c_layout)?;

    c.make_unique()?;
    let device = B::try_device().map_err(|source| B::dispatch_error(MATMUL, source))?;
    let [m, lhs_k] = lhs.shape();
    let [rhs_k, n] = rhs.shape();
    if lhs_k == 0 && rhs_k == 0 && out.shape() == [m, n] {
        return zero_k_zero_output::<B, T>(MATMUL, device, c, c_layout, |buf| {
            zero_full(device, buf)
        });
    }
    B::Operations::default()
        .matmul_into(
            device,
            StridedView::new(B::buffer(a), &lhs),
            StridedView::new(B::buffer(b), &rhs),
            StridedView::new(B::buffer(c), &out),
        )
        .map_err(|source| B::dispatch_error(MATMUL, source))
}

fn batched_matmul_impl<B, T>(
    a: &B::DeviceBuffer<T>,
    a_layout: &Layout,
    b: &B::DeviceBuffer<T>,
    b_layout: &Layout,
    c: &mut B::DeviceBuffer<T>,
    c_layout: &Layout,
    zero_full: impl FnOnce(&B::Device, &mut B::DeviceBuffer<T>) -> Option<Result<(), B::Error>>,
) -> Result<(), B::Error>
where
    B: MatmulBackend<T>,
    T: Scalar + leto_ops::Scalar,
{
    let lhs = ranked_exact::<3>(BATCHED_MATMUL, a_layout)?;
    let rhs = ranked_exact::<3>(BATCHED_MATMUL, b_layout)?;
    let out = ranked_exact::<3>(BATCHED_MATMUL, c_layout)?;

    c.make_unique()?;
    let device = B::try_device().map_err(|source| B::dispatch_error(BATCHED_MATMUL, source))?;
    let [lhs_b, m, lhs_k] = lhs.shape();
    let [rhs_b, rhs_k, n] = rhs.shape();
    let [out_b, out_m, out_n] = out.shape();
    if lhs_k == 0
        && rhs_k == 0
        && out_m == m
        && out_n == n
        && (lhs_b == out_b || lhs_b == 1)
        && (rhs_b == out_b || rhs_b == 1)
    {
        return zero_k_zero_output::<B, T>(BATCHED_MATMUL, device, c, c_layout, |buf| {
            zero_full(device, buf)
        });
    }
    B::Operations::default()
        .batched_matmul_into(
            device,
            StridedView::new(B::buffer(a), &lhs),
            StridedView::new(B::buffer(b), &rhs),
            StridedView::new(B::buffer(c), &out),
        )
        .map_err(|source| B::dispatch_error(BATCHED_MATMUL, source))
}

fn provider_zero_full<P, T>(
    operation: &'static str,
    device: &P::Device,
    buf: &mut crate::HephaestusStorage<P, T>,
) -> Option<Result<(), P::Error>>
where
    P: HephaestusProvider,
    T: Scalar,
{
    let mut result = None;
    buf.with_buffer_mut(|raw| {
        result = P::fill_zero_buffer(device, raw);
    });
    result.map(|res| {
        res.map_err(|source| P::Error::from(HephaestusBackendError::device(operation, source)))
    })
}

/// Dispatch `c = a · b` for rank-2 operands through the backend's Hephaestus
/// dense-product seam.
///
/// The three layouts are validated and left-padded to rank 2 once here, so
/// every device provider receives the same strided operands and no backend
/// repeats the conversion. The destination detaches from shared storage before
/// writing, preserving other clones and elements outside its output view.
/// When the inner reduction extent is zero and the output is non-empty, the
/// output is explicitly zero-filled so pooled storage never exposes stale data.
///
/// # Errors
///
/// Returns the backend's configuration error when a layout exceeds rank 2 or
/// violates the strided-layout invariant, and the backend's dispatch error when
/// the provider rejects execution.
pub fn matmul<B, T>(
    a: &B::DeviceBuffer<T>,
    a_layout: &Layout,
    b: &B::DeviceBuffer<T>,
    b_layout: &Layout,
    c: &mut B::DeviceBuffer<T>,
    c_layout: &Layout,
) -> Result<(), B::Error>
where
    B: MatmulBackend<T>,
    T: Scalar + leto_ops::Scalar,
{
    matmul_impl::<B, T>(a, a_layout, b, b_layout, c, c_layout, |_, _| None)
}

/// Dispatch rank-3 batched `c[b] = a[b] · b[b]` through the backend's
/// Hephaestus dense-product seam.
///
/// # Errors
///
/// Returns the backend's configuration error when any layout is not rank 3 or
/// violates the strided-layout invariant, and the backend's dispatch error when
/// the provider rejects execution.
pub fn batched_matmul<B, T>(
    a: &B::DeviceBuffer<T>,
    a_layout: &Layout,
    b: &B::DeviceBuffer<T>,
    b_layout: &Layout,
    c: &mut B::DeviceBuffer<T>,
    c_layout: &Layout,
) -> Result<(), B::Error>
where
    B: MatmulBackend<T>,
    T: Scalar + leto_ops::Scalar,
{
    batched_matmul_impl::<B, T>(a, a_layout, b, b_layout, c, c_layout, |_, _| None)
}

pub(crate) fn matmul_on_provider<P, T>(
    a: &crate::HephaestusStorage<P, T>,
    a_layout: &Layout,
    b: &crate::HephaestusStorage<P, T>,
    b_layout: &Layout,
    c: &mut crate::HephaestusStorage<P, T>,
    c_layout: &Layout,
) -> Result<(), P::Error>
where
    P: MatmulProvider<T>,
    T: Scalar + leto_ops::Scalar,
{
    matmul_impl::<HephaestusBackend<P>, T>(a, a_layout, b, b_layout, c, c_layout, |device, buf| {
        provider_zero_full(MATMUL, device, buf)
    })
}

/// Dispatch rank-3 batched `c[b] = a[b] · b[b]` through the provider's
/// Hephaestus dense-product seam, using `P::fill_zero_buffer` when `K == 0`.
pub(crate) fn batched_matmul_on_provider<P, T>(
    a: &crate::HephaestusStorage<P, T>,
    a_layout: &Layout,
    b: &crate::HephaestusStorage<P, T>,
    b_layout: &Layout,
    c: &mut crate::HephaestusStorage<P, T>,
    c_layout: &Layout,
) -> Result<(), P::Error>
where
    P: MatmulProvider<T>,
    T: Scalar + leto_ops::Scalar,
{
    batched_matmul_impl::<HephaestusBackend<P>, T>(
        a,
        a_layout,
        b,
        b_layout,
        c,
        c_layout,
        |device, buf| provider_zero_full(BATCHED_MATMUL, device, buf),
    )
}
