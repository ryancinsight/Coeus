//! Reduction sub-trait.
//!
//! [`ReductionOps`] is the interface-segregated sub-trait for all reduction
//! kernel dispatch (reduce, argmax, argmin, topk, cumsum, suffix_sum, cumprod,
//! suffix_prod). The argmax/argmin/topk defaults are CPU-only and route to
//! Leto through [`super::super::CpuBackend`]. Cumulative scan methods are
//! required provider operations; no host-staging default is available.

use coeus_core::{ComputeBackend, FloatElement, Layout, Scalar};

use super::super::defaults;
use super::super::ops::ReductionOp;
use super::super::CpuBackend;

/// Reduction operations along an axis.
///
/// This sub-trait is one of seven concerns that compose
/// [`BackendOps`].  Backends implement `ReductionOps` directly; the
/// blanket impl provides `BackendOps` automatically.
///
/// # Safety
///
/// On `Ok(())`, `reduce`, `argmax`, `argmin`, `topk`, `cumsum`, `suffix_sum`,
/// `cumprod`, and `suffix_prod` must write every logical output element
/// described by their output layouts without reading prior output contents.
/// `topk` must initialize both values and indices. An error may leave
/// destinations partially written; callers must discard uninitialized
/// destinations on error.
///
/// [`BackendOps`]: super::super::BackendOps
pub unsafe trait ReductionOps<T: Scalar>: ComputeBackend {
    /// Reduction operations along an axis.
    ///
    /// [`ReductionOp::Mean`] is float-only and computes through
    /// [`ReductionOps::reduce_mean`].
    ///
    /// # Errors
    ///
    /// Returns the backend-associated error carrying
    /// [`BackendError::FloatOnlyReduction`](coeus_core::BackendError::FloatOnlyReduction)
    /// for [`ReductionOp::Mean`], and when layout validation, provider
    /// execution, or output dispatch fails.
    fn reduce(
        &self,
        op: ReductionOp,
        a: &Self::DeviceBuffer<T>,
        a_layout: &Layout,
        axis: usize,
        c: &mut Self::DeviceBuffer<T>,
        c_layout: &Layout,
    ) -> Result<(), Self::Error>;

    /// Reduce along `axis` with `MeanAxis`.
    ///
    /// Split out from [`reduce`](Self::reduce) because a mean needs a reciprocal
    /// and a product needs multiplication, and both are only meaningful for a
    /// `FloatElement`. Leaving them reachable through the shared `reduce` would
    /// force that bound on every caller -- including `Sum`, `Max` and `Min`,
    /// whose domains are wider and must stay that way.
    ///
    /// # Errors
    ///
    /// Returns the backend-associated error when layout validation, provider
    /// execution, or output dispatch fails.
    fn reduce_mean(
        &self,
        a: &Self::DeviceBuffer<T>,
        a_layout: &Layout,
        axis: usize,
        c: &mut Self::DeviceBuffer<T>,
        c_layout: &Layout,
    ) -> Result<(), Self::Error>
    where
        T: FloatElement;

    /// Reduce along `axis` with `ProductAxis`.
    ///
    /// Split from [`reduce`](Self::reduce) for the same reason as
    /// [`reduce_mean`](Self::reduce_mean).
    ///
    /// # Errors
    ///
    /// Returns the backend-associated error when layout validation, provider
    /// execution, or output dispatch fails.
    fn reduce_prod(
        &self,
        a: &Self::DeviceBuffer<T>,
        a_layout: &Layout,
        axis: usize,
        c: &mut Self::DeviceBuffer<T>,
        c_layout: &Layout,
    ) -> Result<(), Self::Error>
    where
        T: FloatElement;

    /// Compute the indices of the maximum values along `axis`.
    fn argmax(
        &self,
        a: &Self::DeviceBuffer<T>,
        a_layout: &Layout,
        axis: usize,
        c: &mut Self::DeviceBuffer<i64>,
        c_layout: &Layout,
    ) -> Result<(), Self::Error>
    where
        T: leto_ops::Scalar,
        Self: CpuBackend,
    {
        defaults::reductions::argmax(self, a, a_layout, axis, c, c_layout)
    }

    /// Compute the indices of the minimum values along `axis`.
    fn argmin(
        &self,
        a: &Self::DeviceBuffer<T>,
        a_layout: &Layout,
        axis: usize,
        c: &mut Self::DeviceBuffer<i64>,
        c_layout: &Layout,
    ) -> Result<(), Self::Error>
    where
        T: leto_ops::Scalar,
        Self: CpuBackend,
    {
        defaults::reductions::argmin(self, a, a_layout, axis, c, c_layout)
    }

    /// Return the `k` largest (or smallest) values and their indices along an axis.
    #[expect(
        clippy::too_many_arguments,
        reason = "ratchet ATLAS-COEUS-LINT-RATCHET-097"
    )]
    fn topk(
        &self,
        a: &Self::DeviceBuffer<T>,
        a_layout: &Layout,
        k: usize,
        axis: usize,
        largest: bool,
        values: &mut Self::DeviceBuffer<T>,
        values_layout: &Layout,
        indices: &mut Self::DeviceBuffer<i64>,
        indices_layout: &Layout,
    ) -> Result<(), Self::Error>
    where
        T: leto_ops::Scalar,
        Self: CpuBackend,
    {
        defaults::reductions::topk(
            self,
            a,
            a_layout,
            k,
            axis,
            largest,
            values,
            values_layout,
            indices,
            indices_layout,
        )
    }

    /// Inclusive cumulative sum along an axis through the selected provider.
    fn cumsum(
        &self,
        a: &Self::DeviceBuffer<T>,
        a_layout: &Layout,
        axis: usize,
        c: &mut Self::DeviceBuffer<T>,
        c_layout: &Layout,
    ) -> Result<(), Self::Error>
    where
        T: leto_ops::Scalar;

    /// Inclusive cumulative suffix sum through the selected provider.
    fn suffix_sum(
        &self,
        a: &Self::DeviceBuffer<T>,
        a_layout: &Layout,
        axis: usize,
        c: &mut Self::DeviceBuffer<T>,
        c_layout: &Layout,
    ) -> Result<(), Self::Error>
    where
        T: leto_ops::Scalar;

    /// Inclusive cumulative product through the selected provider.
    fn cumprod(
        &self,
        a: &Self::DeviceBuffer<T>,
        a_layout: &Layout,
        axis: usize,
        c: &mut Self::DeviceBuffer<T>,
        c_layout: &Layout,
    ) -> Result<(), Self::Error>
    where
        T: leto_ops::Scalar;

    /// Inclusive cumulative suffix product through the selected provider.
    fn suffix_prod(
        &self,
        a: &Self::DeviceBuffer<T>,
        a_layout: &Layout,
        axis: usize,
        c: &mut Self::DeviceBuffer<T>,
        c_layout: &Layout,
    ) -> Result<(), Self::Error>
    where
        T: leto_ops::Scalar;

    /// Optional on-device rank-2 argmax along the last axis (`axis = 1`),
    /// returning a compact `u32` buffer of length `rows` (ties break to the
    /// lowest index).
    ///
    /// Returning `None` directs callers to use the host fallback.
    fn try_argmax_last_dim_u32(
        &self,
        _input: &Self::DeviceBuffer<T>,
        _rows: usize,
        _cols: usize,
    ) -> Option<Result<Self::DeviceBuffer<u32>, Self::Error>> {
        None
    }
}
