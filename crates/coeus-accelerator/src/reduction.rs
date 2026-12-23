use crate::{
    backend::{HephaestusBackend, HephaestusProvider},
    error::{layout_error, HephaestusBackendError},
    layout::{ranked, ranked_axis},
    storage::HephaestusStorage,
};
use coeus_core::{ClosedReduction, FloatElement, Layout, Scalar, StorageMut};
use coeus_ops::ReductionOp;
use hephaestus_core::{
    AxisReductionOps, CombineExpr, ComputeDevice, IdentityToken, MaxOp, MinOp, OpIdentity,
    ScanDirection, ScanOps, StridedView, SumOp,
};
use leto::Layout as LetoLayout;

/// Cumulative operation selected by a provider scan dispatch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScanOperation {
    /// Inclusive cumulative addition.
    Sum,
    /// Inclusive cumulative multiplication.
    Product,
}

/// Dispatches Coeus reduction requests through one Hephaestus axis seam.
pub trait AxisReductionDispatch<D: ComputeDevice, T: eunomia::Pod> {
    /// Execute one Coeus reduction operation.
    fn reduce(
        device: &D,
        operation: ClosedReduction,
        input: RankedOperand<'_, D::Buffer<T>, 2>,
        axis: usize,
        output: RankedOperand<'_, D::Buffer<T>, 2>,
    ) -> hephaestus_core::Result<()>;

    /// Execute the float-only mean reduction; the caller holds the
    /// `FloatElement` bound, so the kernel never sees integer division.
    fn mean(
        device: &D,
        input: RankedOperand<'_, D::Buffer<T>, 2>,
        axis: usize,
        output: RankedOperand<'_, D::Buffer<T>, 2>,
    ) -> hephaestus_core::Result<()>;

    /// Execute one Coeus rank-3 reduction operation.
    fn reduce3(
        device: &D,
        operation: ClosedReduction,
        input: RankedOperand<'_, D::Buffer<T>, 3>,
        axis: usize,
        output: RankedOperand<'_, D::Buffer<T>, 3>,
    ) -> hephaestus_core::Result<()>;

    /// Execute the float-only rank-3 mean reduction; the caller holds the
    /// `FloatElement` bound, so the kernel never sees integer division.
    fn mean3(
        device: &D,
        input: RankedOperand<'_, D::Buffer<T>, 3>,
        axis: usize,
        output: RankedOperand<'_, D::Buffer<T>, 3>,
    ) -> hephaestus_core::Result<()>;
}

impl<D, T, R> AxisReductionDispatch<D, T> for R
where
    D: ComputeDevice,
    T: eunomia::Pod
        + hephaestus_core::DialectScalar<R::Dialect>
        + OpIdentity<SumOp>
        + OpIdentity<hephaestus_core::ProdOp>
        + OpIdentity<MinOp>
        + OpIdentity<MaxOp>
        + IdentityToken<SumOp, R::Dialect>
        + IdentityToken<hephaestus_core::ProdOp, R::Dialect>
        + IdentityToken<MinOp, R::Dialect>
        + IdentityToken<MaxOp, R::Dialect>,
    R: AxisReductionOps<D, T> + Default,
    SumOp: CombineExpr<R::Dialect>,
    hephaestus_core::ProdOp: CombineExpr<R::Dialect>,
    MinOp: CombineExpr<R::Dialect>,
    MaxOp: CombineExpr<R::Dialect>,
{
    fn reduce(
        device: &D,
        operation: ClosedReduction,
        input: RankedOperand<'_, D::Buffer<T>, 2>,
        axis: usize,
        output: RankedOperand<'_, D::Buffer<T>, 2>,
    ) -> hephaestus_core::Result<()> {
        let operations = R::default();
        let input = StridedView::new(input.buffer, input.layout);
        let output = StridedView::new(output.buffer, output.layout);
        match operation {
            ClosedReduction::Sum => {
                operations.reduce_axis_into::<SumOp>(device, input, axis, output)
            }
            ClosedReduction::Prod => {
                operations.reduce_axis_into::<hephaestus_core::ProdOp>(device, input, axis, output)
            }
            ClosedReduction::Min => operations.min_axis_into(device, input, axis, output),
            ClosedReduction::Max => operations.max_axis_into(device, input, axis, output),
        }
    }

    fn mean(
        device: &D,
        input: RankedOperand<'_, D::Buffer<T>, 2>,
        axis: usize,
        output: RankedOperand<'_, D::Buffer<T>, 2>,
    ) -> hephaestus_core::Result<()> {
        let operations = R::default();
        let input = StridedView::new(input.buffer, input.layout);
        let output = StridedView::new(output.buffer, output.layout);
        operations.mean_axis_into(device, input, axis, output)
    }

    fn reduce3(
        device: &D,
        operation: ClosedReduction,
        input: RankedOperand<'_, D::Buffer<T>, 3>,
        axis: usize,
        output: RankedOperand<'_, D::Buffer<T>, 3>,
    ) -> hephaestus_core::Result<()> {
        let operations = R::default();
        let input = StridedView::new(input.buffer, input.layout);
        let output = StridedView::new(output.buffer, output.layout);
        match operation {
            ClosedReduction::Sum => {
                operations.reduce_axis3_into::<SumOp>(device, input, axis, output)
            }
            ClosedReduction::Prod => {
                operations.reduce_axis3_into::<hephaestus_core::ProdOp>(device, input, axis, output)
            }
            ClosedReduction::Min => operations.min_axis3_into(device, input, axis, output),
            ClosedReduction::Max => operations.max_axis3_into(device, input, axis, output),
        }
    }

    fn mean3(
        device: &D,
        input: RankedOperand<'_, D::Buffer<T>, 3>,
        axis: usize,
        output: RankedOperand<'_, D::Buffer<T>, 3>,
    ) -> hephaestus_core::Result<()> {
        let operations = R::default();
        let input = StridedView::new(input.buffer, input.layout);
        let output = StridedView::new(output.buffer, output.layout);
        operations.mean_axis3_into(device, input, axis, output)
    }
}

/// Dispatches Coeus scans through one Hephaestus scan seam.
pub trait ScanDispatch<D: ComputeDevice, T: eunomia::Pod> {
    /// Execute one Coeus scan operation.
    fn scan(
        device: &D,
        input: RankedOperand<'_, D::Buffer<T>, 2>,
        axis: usize,
        operation: ScanOperation,
        direction: ScanDirection,
        output: RankedOperand<'_, D::Buffer<T>, 2>,
    ) -> hephaestus_core::Result<()>;
}

impl<D, T, S> ScanDispatch<D, T> for S
where
    D: ComputeDevice,
    T: eunomia::Pod
        + hephaestus_core::DialectScalar<S::Dialect>
        + OpIdentity<hephaestus_core::CumSumOp>
        + OpIdentity<hephaestus_core::CumProdOp>
        + IdentityToken<hephaestus_core::CumSumOp, S::Dialect>
        + IdentityToken<hephaestus_core::CumProdOp, S::Dialect>,
    S: ScanOps<D, T> + Default,
    hephaestus_core::CumSumOp: CombineExpr<S::Dialect>,
    hephaestus_core::CumProdOp: CombineExpr<S::Dialect>,
{
    fn scan(
        device: &D,
        input: RankedOperand<'_, D::Buffer<T>, 2>,
        axis: usize,
        operation: ScanOperation,
        direction: ScanDirection,
        output: RankedOperand<'_, D::Buffer<T>, 2>,
    ) -> hephaestus_core::Result<()> {
        let operations = S::default();
        let input = StridedView::new(input.buffer, input.layout);
        let output = StridedView::new(output.buffer, output.layout);
        match operation {
            ScanOperation::Sum => {
                let prepared = operations.prepare_scan_axis::<hephaestus_core::CumSumOp, 2>(
                    device, input, axis, direction, output,
                )?;
                operations.dispatch_scan(device, &prepared)
            }
            ScanOperation::Product => {
                let prepared = operations.prepare_scan_axis::<hephaestus_core::CumProdOp, 2>(
                    device, input, axis, direction, output,
                )?;
                operations.dispatch_scan(device, &prepared)
            }
        }
    }
}

/// A fixed-rank Hephaestus buffer paired with its logical Leto layout.
#[derive(Clone, Copy)]
pub struct RankedOperand<'a, B, const N: usize> {
    /// Typed device buffer handle.
    pub buffer: &'a B,
    /// Logical shape, strides, and offset.
    pub layout: &'a LetoLayout<N>,
}

/// Provider implementation of scalar-specific rank-2/rank-3 reduction and scan
/// kernels.
///
/// # Safety
///
/// When `reduce`, `mean`, `reduce3`, `mean3`, or `scan` returns `Ok(())`, it
/// must initialize every logical output element and must not read its prior
/// contents. An error may leave a partially written output; callers must
/// discard it.
pub unsafe trait ReductionProvider<T>: HephaestusProvider
where
    T: Scalar + leto_ops::Scalar,
{
    /// Provider-owned axis-reduction kernel bundle.
    type AxisOperations: AxisReductionOps<Self::Device, T>
        + AxisReductionDispatch<Self::Device, T>
        + Default;

    /// Provider-owned scan kernel bundle.
    type ScanOperations: ScanOps<Self::Device, T> + ScanDispatch<Self::Device, T> + Default;

    /// Reduce a rank-2 strided input into a keep-dimension output.
    fn reduce(
        device: &Self::Device,
        op: ClosedReduction,
        input: RankedOperand<'_, <Self::Device as ComputeDevice>::Buffer<T>, 2>,
        axis: usize,
        output: RankedOperand<'_, <Self::Device as ComputeDevice>::Buffer<T>, 2>,
    ) -> hephaestus_core::Result<()> {
        Self::AxisOperations::reduce(device, op, input, axis, output)
    }

    /// Mean-reduce a rank-2 strided input into a keep-dimension output.
    ///
    /// The caller holds the `FloatElement` bound; this seam never sees
    /// integer element types.
    fn mean(
        device: &Self::Device,
        input: RankedOperand<'_, <Self::Device as ComputeDevice>::Buffer<T>, 2>,
        axis: usize,
        output: RankedOperand<'_, <Self::Device as ComputeDevice>::Buffer<T>, 2>,
    ) -> hephaestus_core::Result<()> {
        Self::AxisOperations::mean(device, input, axis, output)
    }

    /// Reduce a rank-3 strided input into a keep-dimension output.
    fn reduce3(
        device: &Self::Device,
        op: ClosedReduction,
        input: RankedOperand<'_, <Self::Device as ComputeDevice>::Buffer<T>, 3>,
        axis: usize,
        output: RankedOperand<'_, <Self::Device as ComputeDevice>::Buffer<T>, 3>,
    ) -> hephaestus_core::Result<()> {
        Self::AxisOperations::reduce3(device, op, input, axis, output)
    }

    /// Mean-reduce a rank-3 strided input into a keep-dimension output.
    ///
    /// The caller holds the `FloatElement` bound; this seam never sees
    /// integer element types.
    fn mean3(
        device: &Self::Device,
        input: RankedOperand<'_, <Self::Device as ComputeDevice>::Buffer<T>, 3>,
        axis: usize,
        output: RankedOperand<'_, <Self::Device as ComputeDevice>::Buffer<T>, 3>,
    ) -> hephaestus_core::Result<()> {
        Self::AxisOperations::mean3(device, input, axis, output)
    }

    /// Execute an inclusive prefix or suffix scan over a rank-2 strided input.
    fn scan(
        device: &Self::Device,
        input: RankedOperand<'_, <Self::Device as ComputeDevice>::Buffer<T>, 2>,
        axis: usize,
        operation: ScanOperation,
        direction: ScanDirection,
        output: RankedOperand<'_, <Self::Device as ComputeDevice>::Buffer<T>, 2>,
    ) -> hephaestus_core::Result<()> {
        Self::ScanOperations::scan(device, input, axis, operation, direction, output)
    }

    /// Optional on-device rank-2 argmax along the last axis (`axis = 1`),
    /// returning a compact `u32` buffer of length `rows`.
    ///
    /// Returning `None` directs callers to fall back to the host path.
    fn try_argmax_last_dim_u32(
        _input: &<Self::Device as ComputeDevice>::Buffer<T>,
        _rows: usize,
        _cols: usize,
    ) -> Option<hephaestus_core::Result<<Self::Device as ComputeDevice>::Buffer<u32>>> {
        None
    }
}

struct ScanRequest<'a, P, T>
where
    P: HephaestusProvider,
    T: eunomia::Pod,
{
    input: &'a HephaestusStorage<P, T>,
    input_layout: &'a Layout,
    axis: usize,
    operation_kind: ScanOperation,
    direction: ScanDirection,
    output: &'a mut HephaestusStorage<P, T>,
    output_layout: &'a Layout,
    operation: &'static str,
}

// SAFETY: Overwrite methods initialize every logical output on success; accumulation methods require initialized outputs.
unsafe impl<P, T> coeus_ops::ReductionOps<T> for HephaestusBackend<P>
where
    P: ReductionProvider<T>,
    T: Scalar + leto_ops::Scalar,
{
    fn reduce(
        &self,
        op: ReductionOp,
        a: &Self::DeviceBuffer<T>,
        a_layout: &Layout,
        axis: usize,
        c: &mut Self::DeviceBuffer<T>,
        c_layout: &Layout,
    ) -> Result<(), Self::Error> {
        let op = ClosedReduction::from_op("reduce", op)?;
        self.dispatch_axis_reduction(
            "reduce",
            a,
            a_layout,
            axis,
            c,
            c_layout,
            |d, inp, ax, out| P::reduce(d, op, inp, ax, out),
            |d, inp, ax, out| P::reduce3(d, op, inp, ax, out),
        )
    }

    fn reduce_mean(
        &self,
        a: &Self::DeviceBuffer<T>,
        a_layout: &Layout,
        axis: usize,
        c: &mut Self::DeviceBuffer<T>,
        c_layout: &Layout,
    ) -> Result<(), Self::Error>
    where
        T: FloatElement,
    {
        self.dispatch_axis_reduction(
            "reduce_mean",
            a,
            a_layout,
            axis,
            c,
            c_layout,
            P::mean,
            P::mean3,
        )
    }

    fn reduce_prod(
        &self,
        a: &Self::DeviceBuffer<T>,
        a_layout: &Layout,
        axis: usize,
        c: &mut Self::DeviceBuffer<T>,
        c_layout: &Layout,
    ) -> Result<(), Self::Error>
    where
        T: FloatElement,
    {
        self.reduce(ReductionOp::Prod, a, a_layout, axis, c, c_layout)
    }

    fn cumsum(
        &self,
        a: &Self::DeviceBuffer<T>,
        a_layout: &Layout,
        axis: usize,
        c: &mut Self::DeviceBuffer<T>,
        c_layout: &Layout,
    ) -> Result<(), Self::Error> {
        self.scan(ScanRequest {
            input: a,
            input_layout: a_layout,
            axis,
            operation_kind: ScanOperation::Sum,
            direction: ScanDirection::Forward,
            output: c,
            output_layout: c_layout,
            operation: "cumsum",
        })
    }

    fn suffix_sum(
        &self,
        a: &Self::DeviceBuffer<T>,
        a_layout: &Layout,
        axis: usize,
        c: &mut Self::DeviceBuffer<T>,
        c_layout: &Layout,
    ) -> Result<(), Self::Error> {
        self.scan(ScanRequest {
            input: a,
            input_layout: a_layout,
            axis,
            operation_kind: ScanOperation::Sum,
            direction: ScanDirection::Reverse,
            output: c,
            output_layout: c_layout,
            operation: "suffix_sum",
        })
    }

    fn cumprod(
        &self,
        a: &Self::DeviceBuffer<T>,
        a_layout: &Layout,
        axis: usize,
        c: &mut Self::DeviceBuffer<T>,
        c_layout: &Layout,
    ) -> Result<(), Self::Error> {
        self.scan(ScanRequest {
            input: a,
            input_layout: a_layout,
            axis,
            operation_kind: ScanOperation::Product,
            direction: ScanDirection::Forward,
            output: c,
            output_layout: c_layout,
            operation: "cumprod",
        })
    }

    fn suffix_prod(
        &self,
        a: &Self::DeviceBuffer<T>,
        a_layout: &Layout,
        axis: usize,
        c: &mut Self::DeviceBuffer<T>,
        c_layout: &Layout,
    ) -> Result<(), Self::Error> {
        self.scan(ScanRequest {
            input: a,
            input_layout: a_layout,
            axis,
            operation_kind: ScanOperation::Product,
            direction: ScanDirection::Reverse,
            output: c,
            output_layout: c_layout,
            operation: "suffix_prod",
        })
    }

    fn try_argmax_last_dim_u32(
        &self,
        input: &Self::DeviceBuffer<T>,
        rows: usize,
        cols: usize,
    ) -> Option<Result<Self::DeviceBuffer<u32>, Self::Error>> {
        P::try_argmax_last_dim_u32(input.buffer(), rows, cols).map(|res| {
            res.map(|buffer| {
                // SAFETY: `argmax_axis_into` initializes all `rows` output
                // entries (or allocates zeroed length 0).
                unsafe { HephaestusStorage::from_buffer(buffer) }
            })
            .map_err(|source| P::Error::from(HephaestusBackendError::device("argmax", source)))
        })
    }
}

impl<P> HephaestusBackend<P>
where
    P: HephaestusProvider,
{
    #[expect(
        clippy::too_many_arguments,
        reason = "shared axis-reduction dispatcher preserves the ReductionOps contract"
    )]
    fn dispatch_axis_reduction<T, F2, F3>(
        &self,
        operation: &'static str,
        a: &HephaestusStorage<P, T>,
        a_layout: &Layout,
        axis: usize,
        c: &mut HephaestusStorage<P, T>,
        c_layout: &Layout,
        mut run_rank2: F2,
        mut run_rank3: F3,
    ) -> Result<(), P::Error>
    where
        P: ReductionProvider<T>,
        T: Scalar + leto_ops::Scalar,
        F2: FnMut(
            &P::Device,
            RankedOperand<'_, <P::Device as ComputeDevice>::Buffer<T>, 2>,
            usize,
            RankedOperand<'_, <P::Device as ComputeDevice>::Buffer<T>, 2>,
        ) -> hephaestus_core::Result<()>,
        F3: FnMut(
            &P::Device,
            RankedOperand<'_, <P::Device as ComputeDevice>::Buffer<T>, 3>,
            usize,
            RankedOperand<'_, <P::Device as ComputeDevice>::Buffer<T>, 3>,
        ) -> hephaestus_core::Result<()>,
    {
        use coeus_core::BackendError;

        if a_layout.ndim() <= 2 && c_layout.ndim() <= 2 {
            let input_layout = ranked::<2>(operation, a_layout).map_err(layout_error::<P>)?;
            let output_layout = ranked::<2>(operation, c_layout).map_err(layout_error::<P>)?;
            let provider_axis =
                ranked_axis::<2>(operation, a_layout, axis).map_err(layout_error::<P>)?;
            let device = P::try_device().map_err(|source| {
                P::Error::from(HephaestusBackendError::device(operation, source))
            })?;
            c.make_unique()?;
            return run_rank2(
                device,
                RankedOperand {
                    buffer: a.buffer(),
                    layout: &input_layout,
                },
                provider_axis,
                RankedOperand {
                    buffer: c.buffer(),
                    layout: &output_layout,
                },
            )
            .map_err(|source| P::Error::from(HephaestusBackendError::device(operation, source)));
        }

        if a_layout.shape().len() != a_layout.strides().len() {
            return Err(layout_error::<P>(BackendError::LayoutRankMismatch {
                operation,
                lhs: a_layout.shape().len(),
                rhs: a_layout.strides().len(),
            }));
        }
        if c_layout.shape().len() != c_layout.strides().len() {
            return Err(layout_error::<P>(BackendError::LayoutRankMismatch {
                operation,
                lhs: c_layout.shape().len(),
                rhs: c_layout.strides().len(),
            }));
        }
        let rank = a_layout.ndim();
        if axis >= rank {
            return Err(layout_error::<P>(BackendError::AxisOutOfRange {
                operation,
                axis,
                rank,
            }));
        }
        if c_layout.ndim() != rank {
            return Err(layout_error::<P>(BackendError::LayoutRankMismatch {
                operation,
                lhs: rank,
                rhs: c_layout.ndim(),
            }));
        }
        let mut expected = a_layout.shape().to_vec();
        expected[axis] = 1;
        if c_layout.shape() != expected.as_slice() {
            return Err(layout_error::<P>(BackendError::ShapeMismatch {
                operation,
                lhs: expected,
                rhs: c_layout.shape().to_vec(),
            }));
        }
        if !a_layout.is_contiguous() || !c_layout.is_contiguous() {
            return Err(layout_error::<P>(BackendError::Storage {
                operation,
                reason: "rank > 2 axis reduction requires contiguous input and output layouts"
                    .to_owned(),
            }));
        }

        let checked_prod = |dims: &[usize]| -> Result<usize, P::Error> {
            dims.iter().try_fold(1usize, |acc, &d| {
                acc.checked_mul(d).ok_or_else(|| {
                    layout_error::<P>(BackendError::Overflow {
                        operation,
                        reason: "folded reduction extent exceeds usize",
                    })
                })
            })
        };
        let outer = checked_prod(&a_layout.shape()[..axis])?;
        let r = a_layout.shape()[axis];
        let inner = checked_prod(&a_layout.shape()[axis + 1..])?;

        if outer == 0 || inner == 0 {
            c.make_unique()?;
            return Ok(());
        }

        fn mk_layout<P: HephaestusProvider, const N: usize>(
            operation: &'static str,
            shape: [usize; N],
            strides: [usize; N],
            offset: usize,
        ) -> Result<LetoLayout<N>, P::Error> {
            let mut signed = [0isize; N];
            for (dst, &src) in signed.iter_mut().zip(strides.iter()) {
                *dst = isize::try_from(src).map_err(|_| {
                    layout_error::<P>(BackendError::Overflow {
                        operation,
                        reason: "layout stride exceeds isize range",
                    })
                })?;
            }
            LetoLayout::try_new(shape, signed, offset).map_err(|_| {
                layout_error::<P>(BackendError::Overflow {
                    operation,
                    reason: "folded reduction layout violates leto invariant",
                })
            })
        }

        // Pre-validate all folded slice strides and max offsets before mutating `c`.
        let a_slice_stride = r.checked_mul(inner).ok_or_else(|| {
            layout_error::<P>(BackendError::Overflow {
                operation,
                reason: "folded reduction slice stride exceeds usize",
            })
        })?;
        let _ = isize::try_from(inner).map_err(|_| {
            layout_error::<P>(BackendError::Overflow {
                operation,
                reason: "layout stride exceeds isize range",
            })
        })?;
        let _ = isize::try_from(r).map_err(|_| {
            layout_error::<P>(BackendError::Overflow {
                operation,
                reason: "layout stride exceeds isize range",
            })
        })?;
        let last_o = outer - 1;
        let _ = a_layout
            .offset()
            .checked_add(last_o.checked_mul(a_slice_stride).ok_or_else(|| {
                layout_error::<P>(BackendError::Overflow {
                    operation,
                    reason: "folded reduction input offset exceeds usize",
                })
            })?)
            .ok_or_else(|| {
                layout_error::<P>(BackendError::Overflow {
                    operation,
                    reason: "folded reduction input offset exceeds usize",
                })
            })?;
        let _ = c_layout
            .offset()
            .checked_add(last_o.checked_mul(inner).ok_or_else(|| {
                layout_error::<P>(BackendError::Overflow {
                    operation,
                    reason: "folded reduction output offset exceeds usize",
                })
            })?)
            .ok_or_else(|| {
                layout_error::<P>(BackendError::Overflow {
                    operation,
                    reason: "folded reduction output offset exceeds usize",
                })
            })?;

        let device = P::try_device()
            .map_err(|source| P::Error::from(HephaestusBackendError::device(operation, source)))?;
        c.make_unique()?;

        if inner == 1 {
            let in_layout = mk_layout::<P, 2>(operation, [outer, r], [r, 1], a_layout.offset())?;
            let out_layout = mk_layout::<P, 2>(operation, [outer, 1], [1, 1], c_layout.offset())?;
            return run_rank2(
                device,
                RankedOperand {
                    buffer: a.buffer(),
                    layout: &in_layout,
                },
                1,
                RankedOperand {
                    buffer: c.buffer(),
                    layout: &out_layout,
                },
            )
            .map_err(|source| P::Error::from(HephaestusBackendError::device(operation, source)));
        }

        if outer == 1 {
            let in_layout =
                mk_layout::<P, 2>(operation, [r, inner], [inner, 1], a_layout.offset())?;
            let out_layout =
                mk_layout::<P, 2>(operation, [1, inner], [inner, 1], c_layout.offset())?;
            return run_rank2(
                device,
                RankedOperand {
                    buffer: a.buffer(),
                    layout: &in_layout,
                },
                0,
                RankedOperand {
                    buffer: c.buffer(),
                    layout: &out_layout,
                },
            )
            .map_err(|source| P::Error::from(HephaestusBackendError::device(operation, source)));
        }

        let in_layout3 = mk_layout::<P, 3>(
            operation,
            [outer, r, inner],
            [a_slice_stride, inner, 1],
            a_layout.offset(),
        )?;
        let out_layout3 = mk_layout::<P, 3>(
            operation,
            [outer, 1, inner],
            [inner, inner, 1],
            c_layout.offset(),
        )?;
        run_rank3(
            device,
            RankedOperand {
                buffer: a.buffer(),
                layout: &in_layout3,
            },
            1,
            RankedOperand {
                buffer: c.buffer(),
                layout: &out_layout3,
            },
        )
        .map_err(|source| P::Error::from(HephaestusBackendError::device(operation, source)))
    }

    fn scan<T>(&self, request: ScanRequest<'_, P, T>) -> Result<(), P::Error>
    where
        P: ReductionProvider<T>,
        T: Scalar + leto_ops::Scalar,
    {
        let input_layout =
            ranked::<2>(request.operation, request.input_layout).map_err(layout_error::<P>)?;
        let output_layout =
            ranked::<2>(request.operation, request.output_layout).map_err(layout_error::<P>)?;
        let provider_axis = ranked_axis::<2>(request.operation, request.input_layout, request.axis)
            .map_err(layout_error::<P>)?;
        let device = P::try_device().map_err(|source| {
            P::Error::from(HephaestusBackendError::device(request.operation, source))
        })?;
        request.output.make_unique()?;
        P::scan(
            device,
            RankedOperand {
                buffer: request.input.buffer(),
                layout: &input_layout,
            },
            provider_axis,
            request.operation_kind,
            request.direction,
            RankedOperand {
                buffer: request.output.buffer(),
                layout: &output_layout,
            },
        )
        .map_err(|source| P::Error::from(HephaestusBackendError::device(request.operation, source)))
    }
}
