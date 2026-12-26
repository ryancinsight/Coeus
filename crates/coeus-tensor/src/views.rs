// ── Tensor views ──
// Zero-copy slice, transpose, reshape, and permute operations.
// All share the underlying storage — no data copy.

use std::marker::PhantomData;

use crate::tensor::Tensor;
use coeus_core::{ComputeBackend, Layout, Scalar, Shape};

impl<T: Scalar, B: ComputeBackend> Tensor<T, B> {
    #[inline(always)]
    fn with_layout(&self, layout: Layout) -> Self {
        Self {
            saved_version: self.storage_version(),
            storage: self.storage.clone(),
            layout,
            _backend: PhantomData,
        }
    }

    /// Zero-copy slice. Returns a view sharing the same storage.
    /// Writing either side detaches the writer and preserves the other snapshot.
    ///
    /// `ranges` is a slice of `(start, end)` pairs, one per dimension.
    ///
    /// # Panics
    /// If ranges length ≠ ndim, or any range is invalid.
    #[inline]
    pub fn slice(&self, ranges: &[(usize, usize)]) -> Self {
        self.with_layout(self.layout.slice(ranges))
    }

    /// Zero-copy transpose of a 2-D tensor.
    /// Writing either side detaches the writer and preserves the other snapshot.
    ///
    /// # Panics
    /// If ndim ≠ 2.
    #[inline]
    pub fn t(&self) -> Self {
        assert_eq!(self.ndim(), 2, "transpose requires 2D tensor");
        self.permute(&[1, 0])
    }

    /// Zero-copy transpose of the last two dimensions (batched transpose).
    /// Writing either side detaches the writer and preserves the other snapshot.
    ///
    /// Swaps `shape[-2]` and `shape[-1]` (and their strides).  For 2-D
    /// tensors this is identical to `t()`.
    ///
    /// # Panics
    /// If ndim < 2.
    #[inline]
    pub fn t_nd(&self) -> Self {
        let nd = self.ndim();
        assert!(nd >= 2, "t_nd requires at least a 2-D tensor, got {nd}-D");
        let mut dims = (0..nd).collect::<smallvec::SmallVec<[usize; 4]>>();
        dims.swap(nd - 2, nd - 1);
        self.permute(&dims)
    }

    /// Zero-copy reshape (requires contiguous).
    /// Writing either side detaches the writer and preserves the other snapshot.
    ///
    /// # Panics
    /// If total elements don't match, or tensor is non-contiguous.
    #[inline]
    pub fn reshape<S: Into<Shape>>(&self, new_shape: S) -> Self {
        let new_shape = new_shape.into();
        let layout = coeus_cpu::reshape_layout(&self.layout, &new_shape)
            .expect("coeus-cpu reshape validation failed");
        self.with_layout(layout)
    }

    /// Zero-copy permute: re-order dimensions.
    /// Writing either side detaches the writer and preserves the other snapshot.
    ///
    /// `dims` specifies the new order of dimensions.
    #[inline]
    pub fn permute(&self, dims: &[usize]) -> Self {
        let layout = coeus_cpu::permute_layout(&self.layout, dims)
            .expect("coeus-cpu permute validation failed");
        self.with_layout(layout)
    }

    /// Zero-copy broadcast to a target shape.
    /// Writing either side detaches the writer and preserves the other snapshot.
    ///
    /// # Panics
    /// If shapes are not broadcast-compatible.
    #[inline]
    pub fn broadcast<S: Into<Shape>>(&self, target_shape: S) -> Self {
        let target_shape = target_shape.into();
        let layout = coeus_cpu::broadcast_layout(&self.layout, &target_shape)
            .expect("coeus-cpu broadcast validation failed");
        self.with_layout(layout)
    }

    /// Zero-copy squeeze of a specific dimension of size 1.
    /// Writing either side detaches the writer and preserves the other snapshot.
    #[inline]
    pub fn squeeze(&self, axis: usize) -> Self {
        self.with_layout(self.layout.squeeze(axis))
    }

    /// Zero-copy squeeze of all dimensions of size 1.
    /// Writing either side detaches the writer and preserves the other snapshot.
    #[inline]
    pub fn squeeze_all(&self) -> Self {
        self.with_layout(self.layout.squeeze_all())
    }

    /// Zero-copy unsqueeze by inserting a dimension of size 1 at `axis`.
    /// Writing either side detaches the writer and preserves the other snapshot.
    #[inline]
    pub fn unsqueeze(&self, axis: usize) -> Self {
        self.with_layout(self.layout.unsqueeze(axis))
    }
}

/// Transpose marker trait (used in matmul autograd).
pub trait Transpose {
    /// Return the transpose of this value.
    fn transpose(&self) -> Self;
}

impl<T: Scalar, B: ComputeBackend> Transpose for Tensor<T, B> {
    fn transpose(&self) -> Self {
        self.t()
    }
}
