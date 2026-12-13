use crate::backend::{WgpuBackend, WgpuScalar};
use coeus_accelerator::{HephaestusBackend, ReductionProvider};
use coeus_core::{FloatElement, Layout};
use hephaestus_core::{
    CumProdOp, CumSumOp, DialectScalar, IdentityToken, MaxOp, MinOp, OpIdentity, ProdOp, SumOp,
};
use hephaestus_wgpu::{WgpuAxisReductionOps, WgpuScanOps, Wgsl};

// SAFETY: Provider reductions and scans overwrite every logical output on success without reading prior contents.
unsafe impl<T> ReductionProvider<T> for WgpuBackend
where
    T: WgpuScalar
        + leto_ops::Scalar
        + DialectScalar<Wgsl>
        + OpIdentity<SumOp>
        + IdentityToken<SumOp, Wgsl>
        + OpIdentity<ProdOp>
        + IdentityToken<ProdOp, Wgsl>
        + OpIdentity<MinOp>
        + IdentityToken<MinOp, Wgsl>
        + OpIdentity<MaxOp>
        + IdentityToken<MaxOp, Wgsl>
        + OpIdentity<CumSumOp>
        + IdentityToken<CumSumOp, Wgsl>
        + OpIdentity<CumProdOp>
        + IdentityToken<CumProdOp, Wgsl>,
{
    fn euclidean_step<B>(
        map: coeus_ops::reduction::EuclideanStep<'_, T, B>,
        backend: &B,
    ) -> Result<coeus_tensor::Tensor<T, B>, B::Error>
    where
        T: coeus_core::Float,
        B: coeus_accelerator::HephaestusSeamBackend<Device = Self::Device>
            + coeus_ops::ElementwiseOps<T>
            + coeus_ops::ReductionOps<T>
            + Default,
    {
        static KERNELS: std::sync::OnceLock<
            coeus_accelerator::EuclideanKernels<hephaestus_wgpu::WgpuDevice>,
        > = std::sync::OnceLock::new();
        coeus_accelerator::fused_euclidean(
            map,
            backend,
            &KERNELS,
            &hephaestus_wgpu::WgpuFusionOps,
            &hephaestus_wgpu::WgpuFullReductionOps,
        )
    }

    type AxisOperations = WgpuAxisReductionOps;
    type ScanOperations = WgpuScanOps;
}

// SAFETY: Overwrite methods initialize every logical output on success; accumulation methods require initialized outputs.
unsafe impl<T> coeus_ops::ReductionOps<T> for WgpuBackend
where
    T: WgpuScalar + leto_ops::Scalar + DialectScalar<Wgsl>,
    WgpuBackend: ReductionProvider<T>,
{
    fn euclidean_step(
        &self,
        map: coeus_ops::reduction::EuclideanStep<'_, T, Self>,
    ) -> Result<coeus_tensor::Tensor<T, Self>, Self::Error>
    where
        T: coeus_core::Float,
        Self: coeus_ops::ElementwiseOps<T> + Default,
    {
        <Self as ReductionProvider<T>>::euclidean_step(map, self)
    }

    #[inline]
    fn reduce(
        &self,
        op: coeus_ops::ReductionOp,
        a: &Self::DeviceBuffer<T>,
        a_layout: &Layout,
        axis: usize,
        c: &mut Self::DeviceBuffer<T>,
        c_layout: &Layout,
    ) -> Result<(), Self::Error> {
        HephaestusBackend::<WgpuBackend>::new().reduce(op, a, a_layout, axis, c, c_layout)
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
        HephaestusBackend::<WgpuBackend>::new().reduce_mean(a, a_layout, axis, c, c_layout)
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
        self.reduce(coeus_ops::ReductionOp::Prod, a, a_layout, axis, c, c_layout)
    }

    #[inline]
    fn cumsum(
        &self,
        a: &Self::DeviceBuffer<T>,
        a_layout: &Layout,
        axis: usize,
        c: &mut Self::DeviceBuffer<T>,
        c_layout: &Layout,
    ) -> Result<(), Self::Error>
    where
        T: leto_ops::Scalar,
    {
        HephaestusBackend::<WgpuBackend>::new().cumsum(a, a_layout, axis, c, c_layout)
    }

    #[inline]
    fn suffix_sum(
        &self,
        a: &Self::DeviceBuffer<T>,
        a_layout: &Layout,
        axis: usize,
        c: &mut Self::DeviceBuffer<T>,
        c_layout: &Layout,
    ) -> Result<(), Self::Error>
    where
        T: leto_ops::Scalar,
    {
        HephaestusBackend::<WgpuBackend>::new().suffix_sum(a, a_layout, axis, c, c_layout)
    }

    #[inline]
    fn cumprod(
        &self,
        a: &Self::DeviceBuffer<T>,
        a_layout: &Layout,
        axis: usize,
        c: &mut Self::DeviceBuffer<T>,
        c_layout: &Layout,
    ) -> Result<(), Self::Error>
    where
        T: leto_ops::Scalar,
    {
        HephaestusBackend::<WgpuBackend>::new().cumprod(a, a_layout, axis, c, c_layout)
    }

    #[inline]
    fn suffix_prod(
        &self,
        a: &Self::DeviceBuffer<T>,
        a_layout: &Layout,
        axis: usize,
        c: &mut Self::DeviceBuffer<T>,
        c_layout: &Layout,
    ) -> Result<(), Self::Error>
    where
        T: leto_ops::Scalar,
    {
        HephaestusBackend::<WgpuBackend>::new().suffix_prod(a, a_layout, axis, c, c_layout)
    }
}
