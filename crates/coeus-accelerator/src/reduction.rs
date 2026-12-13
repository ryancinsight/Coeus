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

/// Provider implementation of scalar-specific rank-2 reduction and scan
/// kernels.
///
/// # Safety
///
/// When `reduce`, `mean`, or `scan` returns `Ok(())`, it must initialize
/// every logical output element and must not read its prior contents. An
/// error may leave a partially written output; callers must discard it.
pub unsafe trait ReductionProvider<T>: HephaestusProvider
where
    T: Scalar + leto_ops::Scalar,
{
    /// Apply a Euclidean step through the native backend.
    ///
    /// # Errors
    /// Propagates shape, storage and execution errors.
    fn euclidean_step<B>(
        map: coeus_ops::reduction::EuclideanStep<'_, T, B>,
        backend: &B,
    ) -> Result<coeus_tensor::Tensor<T, B>, B::Error>
    where
        T: coeus_core::Float,
        B: crate::HephaestusSeamBackend<Device = Self::Device>
            + coeus_ops::ElementwiseOps<T>
            + coeus_ops::ReductionOps<T>
            + Default,
    {
        map.evaluate(backend)
    }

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
    fn euclidean_step(
        &self,
        map: coeus_ops::reduction::EuclideanStep<'_, T, Self>,
    ) -> Result<coeus_tensor::Tensor<T, Self>, Self::Error>
    where
        T: coeus_core::Float,
        Self: coeus_ops::ElementwiseOps<T> + Default,
    {
        P::euclidean_step(map, self)
    }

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
        let input_layout = ranked::<2>("reduce", a_layout).map_err(layout_error::<P>)?;
        let output_layout = ranked::<2>("reduce", c_layout).map_err(layout_error::<P>)?;
        let provider_axis =
            ranked_axis::<2>("reduce", a_layout, axis).map_err(layout_error::<P>)?;
        let device = P::try_device()
            .map_err(|source| P::Error::from(HephaestusBackendError::device("reduce", source)))?;
        c.make_unique()?;
        P::reduce(
            device,
            op,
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
        .map_err(|source| P::Error::from(HephaestusBackendError::device("reduce", source)))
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
        let input_layout = ranked::<2>("reduce_mean", a_layout).map_err(layout_error::<P>)?;
        let output_layout = ranked::<2>("reduce_mean", c_layout).map_err(layout_error::<P>)?;
        let provider_axis =
            ranked_axis::<2>("reduce_mean", a_layout, axis).map_err(layout_error::<P>)?;
        let device = P::try_device().map_err(|source| {
            P::Error::from(HephaestusBackendError::device("reduce_mean", source))
        })?;
        c.make_unique()?;
        P::mean(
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
        .map_err(|source| P::Error::from(HephaestusBackendError::device("reduce_mean", source)))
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
}

impl<P> HephaestusBackend<P>
where
    P: HephaestusProvider,
{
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
