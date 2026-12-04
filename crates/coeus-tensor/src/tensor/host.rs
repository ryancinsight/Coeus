//! Shared host reads for logical tensors and their views.

use super::Tensor;
use coeus_core::{BackendError, ComputeBackend, Scalar, Storage};
use std::borrow::Cow;

fn host_layout_error(reason: impl Into<String>) -> BackendError {
    BackendError::Storage {
        operation: "tensor host materialization",
        reason: reason.into(),
    }
}

impl<T: Scalar, B: ComputeBackend> Tensor<T, B> {
    /// Materialize logical tensor values in row-major order on the host.
    ///
    /// Device-backed storage is read through the backend. Views are compacted
    /// according to their layout, returning independent storage.
    #[inline]
    pub fn to_vec_on(&self, backend: &B) -> Result<Vec<T>, B::Error> {
        Ok(self.host_cow_on(backend)?.into_owned())
    }

    /// Expose logical row-major host values, borrowing when storage permits.
    ///
    /// Contiguous CPU-addressable views borrow their logical span, including
    /// views with nonzero offsets. Empty views borrow an empty slice. Strided
    /// views materialize their logical values. Device-backed storage is read
    /// through the backend.
    ///
    /// # Errors
    ///
    /// Returns a typed error if the layout is invalid, its size overflows,
    /// or a required backend transfer fails.
    pub fn host_cow_on<'a>(&'a self, backend: &B) -> Result<Cow<'a, [T]>, B::Error> {
        let shape = self.shape();
        if shape.len() != self.strides().len() {
            return Err(host_layout_error("shape and strides have different ranks").into());
        }
        if shape.contains(&0) {
            // No physical address belongs to an empty view. Slicing several
            // axes can leave its metadata offset past the end of the allocation.
            return Ok(Cow::Borrowed(&[]));
        }
        let numel = Self::checked_numel(shape, "tensor host materialization")?;
        let physical_len = Storage::len(&self.storage);
        let range = if self.is_contiguous() {
            let start = self.layout.offset();
            let end = start
                .checked_add(numel)
                .filter(|&end| end <= physical_len)
                .ok_or_else(|| host_layout_error("contiguous span exceeds storage"))?;
            Some(start..end)
        } else {
            None
        };

        let materialize = |physical: &[T]| {
            coeus_cpu::contiguous_values(&self.layout, physical)
                .map(Cow::Owned)
                .map_err(|error| host_layout_error(error.to_string()).into())
        };
        if let Some(physical) = self.storage.try_as_slice() {
            return match range {
                Some(range) => Ok(Cow::Borrowed(&physical[range])),
                None => materialize(physical),
            };
        }

        let mut physical = vec![T::ZERO; physical_len];
        backend.copy_to_host(&self.storage, &mut physical)?;
        match range {
            Some(range) if range.len() == physical_len => Ok(Cow::Owned(physical)),
            Some(range) => Ok(Cow::Owned(physical[range].to_vec())),
            None => materialize(&physical),
        }
    }
}
