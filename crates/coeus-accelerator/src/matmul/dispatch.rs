use super::provider::MatmulBackend;
use crate::layout::{ranked, ranked_exact};
use coeus_core::{Layout, Scalar, StorageMut};
use hephaestus_core::{DenseProductOps, StridedView};

const MATMUL: &str = "matmul";
const BATCHED_MATMUL: &str = "batched_matmul";

/// Dispatch `c = a · b` for rank-2 operands through the backend's Hephaestus
/// dense-product seam.
///
/// The three layouts are validated and left-padded to rank 2 once here, so
/// every device provider receives the same strided operands and no backend
/// repeats the conversion. The destination detaches from shared storage before
/// writing, preserving other clones and elements outside its output view.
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
    let lhs = ranked::<2>(MATMUL, a_layout)?;
    let rhs = ranked::<2>(MATMUL, b_layout)?;
    let out = ranked::<2>(MATMUL, c_layout)?;

    c.make_unique()?;
    let device = B::try_device().map_err(|source| B::dispatch_error(MATMUL, source))?;
    B::Operations::default()
        .matmul_into(
            device,
            StridedView::new(B::buffer(a), &lhs),
            StridedView::new(B::buffer(b), &rhs),
            StridedView::new(B::buffer(c), &out),
        )
        .map_err(|source| B::dispatch_error(MATMUL, source))
}

/// Dispatch rank-3 batched `c[b] = a[b] · b[b]` through the backend's
/// Hephaestus dense-product seam.
///
/// The three layouts are validated at exact rank 3 once here, so every device
/// provider receives the same strided operands in one batched submission
/// without falling back to a host slice loop. The destination detaches from
/// shared storage before writing, preserving other clones and elements outside
/// its output view.
///
/// # Errors
///
/// Returns the backend's configuration error when a layout is not rank 3 or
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
    let lhs = ranked_exact::<3>(BATCHED_MATMUL, a_layout)?;
    let rhs = ranked_exact::<3>(BATCHED_MATMUL, b_layout)?;
    let out = ranked_exact::<3>(BATCHED_MATMUL, c_layout)?;

    c.make_unique()?;
    let device = B::try_device().map_err(|source| B::dispatch_error(BATCHED_MATMUL, source))?;
    B::Operations::default()
        .batched_matmul_into(
            device,
            StridedView::new(B::buffer(a), &lhs),
            StridedView::new(B::buffer(b), &rhs),
            StridedView::new(B::buffer(c), &out),
        )
        .map_err(|source| B::dispatch_error(BATCHED_MATMUL, source))
}
