use coeus_core::{BackendError, Layout, Scalar, Shape, Strides};
use coeus_tensor::Tensor;

use crate::backend_ops::BackendOps;
use crate::layout::offsets::Offsets;

pub(super) struct BatchPlan {
    shape: Shape,
    lhs_batches: usize,
    rhs_batches: usize,
    operation: &'static str,
}

impl BatchPlan {
    #[inline]
    pub(super) fn new(a: &[usize], b: &[usize], operation: &'static str) -> Self {
        assert!(a.len() >= 2, "{operation}: A must be at least rank 2");
        assert!(b.len() >= 2, "{operation}: B must be at least rank 2");
        let (lhs, a) = a.split_at(a.len() - 2);
        let (rhs, b) = b.split_at(b.len() - 2);
        assert_eq!(a[1], b[0], "{operation}: inner dimension mismatch");
        let lhs_batches: usize = lhs.iter().product();
        let rhs_batches: usize = rhs.iter().product();
        let batch_shape = if lhs_batches == 1 && !(rhs_batches == 1 && rhs.is_empty()) {
            rhs
        } else if rhs_batches == 1 {
            lhs
        } else {
            assert_eq!(
                lhs, rhs,
                "{operation}: non-singleton batch dimensions must match exactly"
            );
            lhs
        };
        let mut shape = Shape::from(batch_shape);
        shape.push(a[0]);
        shape.push(b[1]);
        Self {
            shape,
            lhs_batches,
            rhs_batches,
            operation,
        }
    }

    #[inline]
    pub(super) fn shape(&self) -> &Shape {
        &self.shape
    }

    #[inline]
    pub(super) fn execute<const ACCUMULATE: bool, T: Scalar, B: BackendOps<T> + Default>(
        &self,
        a: &Tensor<T, B>,
        b: &Tensor<T, B>,
        out: &mut Tensor<T, B>,
        backend: &B,
    ) -> Result<(), B::Error> {
        if a.ndim() == 2 && b.ndim() == 2 {
            let (storage, layout) = out.storage_mut_and_layout()?;
            return matrix::<ACCUMULATE, T, B>(
                backend,
                a.storage(),
                a.layout(),
                b.storage(),
                b.layout(),
                storage,
                layout,
            );
        }

        let reshaped;
        let output_layout = if out.shape() == self.shape.as_ref() {
            out.layout()
        } else if out.is_contiguous() && out.numel() == self.shape.iter().product::<usize>() {
            // A contiguous accumulation destination may use a different
            // shape for the same row-major sequence.
            let logical = Layout::new(self.shape.clone());
            reshaped = Layout::from_shape_strides(
                self.shape.clone(),
                logical.strides_cloned(),
                out.layout().offset(),
            );
            &reshaped
        } else {
            return Err(BackendError::ShapeMismatch {
                operation: self.operation,
                lhs: out.shape().to_vec(),
                rhs: self.shape.to_vec(),
            }
            .into());
        };
        if ACCUMULATE && !self.shape.contains(&0) && !output_layout.is_contiguous() {
            require_distinct_output(output_layout, self.operation)?;
        }
        let batch_shape = &self.shape[..self.shape.len() - 2];
        if self.shape.contains(&0) {
            return Ok(());
        }
        let batches = batch_shape.iter().product();
        let a_layout = a.layout();
        let b_layout = b.layout();
        if let (Some(lhs), Some(rhs), Some(dst)) = (
            affine_batch(a_layout, self.lhs_batches),
            affine_batch(b_layout, self.rhs_batches),
            affine_batch(output_layout, batches),
        ) {
            let storage = out.storage_mut()?;
            return if ACCUMULATE {
                backend.batched_matmul_accumulate(
                    a.storage(),
                    &lhs,
                    b.storage(),
                    &rhs,
                    storage,
                    &dst,
                )
            } else {
                backend.batched_matmul(a.storage(), &lhs, b.storage(), &rhs, storage, &dst)
            };
        }

        let offsets = Offsets::new(
            batch_shape,
            [a_layout.offset(), b_layout.offset(), output_layout.offset()],
            |axis| {
                [
                    if self.lhs_batches == 1 {
                        0
                    } else {
                        a_layout.strides()[axis]
                    },
                    if self.rhs_batches == 1 {
                        0
                    } else {
                        b_layout.strides()[axis]
                    },
                    output_layout.strides()[axis],
                ]
            },
        );
        let output = matrix_layout(output_layout, 0);
        let storage = out.storage_mut()?;
        for [lhs, rhs, dst] in offsets {
            matrix::<ACCUMULATE, T, B>(
                backend,
                a.storage(),
                &matrix_layout(a_layout, lhs),
                b.storage(),
                &matrix_layout(b_layout, rhs),
                storage,
                &matrix_layout(&output, dst),
            )?;
        }
        Ok(())
    }
}

#[inline]
fn matrix_layout(layout: &Layout, offset: usize) -> Layout {
    let split = layout.ndim() - 2;
    Layout::from_shape_strides(
        Shape::from(&layout.shape()[split..]),
        Strides::from_slice(&layout.strides()[split..]),
        offset,
    )
}

/// For row-major batch enumeration, a flattened step is valid precisely when
/// every active batch axis has that step times the number of inner batches.
#[inline]
fn affine_batch(layout: &Layout, batches: usize) -> Option<Layout> {
    let split = layout.ndim() - 2;
    let mut inner = 1usize;
    let mut step = None;
    for (&extent, &stride) in layout.shape()[..split].iter().zip(layout.strides()).rev() {
        if extent > 1 {
            let batch_step = *step.get_or_insert(stride);
            if batch_step.checked_mul(inner)? != stride {
                return None;
            }
            inner = inner.checked_mul(extent)?;
        }
    }
    Some(Layout::from_shape_strides(
        [batches, layout.shape()[split], layout.shape()[split + 1]].into(),
        Strides::from_slice(&[
            step.unwrap_or(0),
            layout.strides()[split],
            layout.strides()[split + 1],
        ]),
        layout.offset(),
    ))
}

#[inline]
fn matrix<const ACCUMULATE: bool, T: Scalar, B: BackendOps<T>>(
    backend: &B,
    a: &B::DeviceBuffer<T>,
    a_layout: &Layout,
    b: &B::DeviceBuffer<T>,
    b_layout: &Layout,
    out: &mut B::DeviceBuffer<T>,
    out_layout: &Layout,
) -> Result<(), B::Error> {
    if ACCUMULATE {
        backend.matmul_accumulate(a, a_layout, b, b_layout, out, out_layout)
    } else {
        backend.matmul(a, a_layout, b, b_layout, out, out_layout)
    }
}

// Validate the entire destination before any per-matrix write. Validating
// each rank-two slice alone cannot detect aliasing between batches.
fn require_distinct_output(layout: &Layout, operation: &'static str) -> Result<(), BackendError> {
    let storage_error = |error: leto::LetoError| BackendError::Storage {
        operation,
        reason: error.to_string(),
    };
    let strides = layout
        .shape()
        .iter()
        .zip(layout.strides())
        .map(|(&extent, &stride)| {
            if extent <= 1 {
                return Ok(0);
            }
            isize::try_from(stride).map_err(|_| BackendError::Overflow {
                operation,
                reason: "destination stride exceeds isize",
            })
        })
        .collect::<Result<Box<[_]>, _>>()?;
    let layout = leto::LayoutDyn::new(layout.shape().into(), strides, layout.offset())
        .map_err(storage_error)?;
    if !layout.is_injective().map_err(storage_error)? {
        return Err(BackendError::AliasedLayout { operation });
    }
    Ok(())
}
