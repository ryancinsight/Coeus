//! Record both adjoint passes in one Hephaestus stream. Each WGSL
//! provider exposes binary32 as its floating storage format.
use crate::HephaestusSeamBackend;
use coeus_core::Float;
use coeus_tensor::Tensor;
use hephaestus_core::{
    Binding, BindingDecl, CommandStream, DispatchGrid, KernelDevice, KernelInterface, KernelSource,
    Wgsl,
};
use std::borrow::Cow;

struct Coefficients;
struct Apply;

/// Prepared adjoint kernels for one provider-owned WGSL device.
/// Only successful preparations are retained across calls.
pub struct EuclideanKernels<D: KernelDevice<Dialect = Wgsl> + 'static> {
    owner: &'static D,
    coefficients: D::Prepared<Coefficients>,
    apply: D::Prepared<Apply>,
}

impl KernelInterface for Coefficients {
    type Params = [u32; 4];
    const LABEL: &'static str = "coeus-norm-coefficients";
    const BINDINGS: &'static [BindingDecl] = &[
        BindingDecl::read_only::<f32>(),
        BindingDecl::read_only::<f32>(),
        BindingDecl::read_only::<f32>(),
        BindingDecl::read_write::<f32>(),
    ];
    const WORKGROUP: [u32; 3] = [256, 1, 1];
}

impl KernelSource<Wgsl> for Coefficients {
    const ENTRY: &'static str = "main";
    fn source(&self) -> Cow<'static, str> {
        Cow::Borrowed(include_str!("coefficients.wgsl"))
    }
}

impl KernelInterface for Apply {
    type Params = [u32; 4];
    const LABEL: &'static str = "coeus-norm-apply";
    const BINDINGS: &'static [BindingDecl] = &[
        BindingDecl::read_only::<f32>(),
        BindingDecl::read_only::<f32>(),
        BindingDecl::read_write::<f32>(),
    ];
    const WORKGROUP: [u32; 3] = Coefficients::WORKGROUP;
}

impl KernelSource<Wgsl> for Apply {
    const ENTRY: &'static str = "main";
    fn source(&self) -> Cow<'static, str> {
        Cow::Borrowed(include_str!("apply.wgsl"))
    }
}

pub(super) fn dispatch<T: Float, B: HephaestusSeamBackend>(
    x: &Tensor<T, B>,
    scale: &Tensor<T, B>,
    sum: &Tensor<T, B>,
    g: &Tensor<T, B>,
    backend: &B,
    cache: &std::sync::OnceLock<EuclideanKernels<B::Device>>,
) -> Result<Tensor<T, B>, B::Error>
where
    B::Device: KernelDevice<Dialect = Wgsl>,
{
    const OP: &str = "Euclidean adjoint";
    let error = |e| B::dispatch_error(OP, e);
    let index = |n| {
        u32::try_from(n)
            .map_err(|_| B::configuration_error(OP, "logical index exceeds WGSL u32 range".into()))
    };
    let n = x.numel();
    let rows = scale.numel();
    if rows == 0
        || n == 0
        || g.shape() != scale.shape()
        || sum.shape() != scale.shape()
        || !n.is_multiple_of(rows)
    {
        return Err(B::configuration_error(
            OP,
            "invalid reduction or seed shape".into(),
        ));
    }
    let width = n / rows;
    let stride = if rows == 1 {
        1
    } else {
        let mut dims = x
            .shape()
            .iter()
            .zip(scale.shape())
            .enumerate()
            .filter(|(_, (a, b))| a != b);
        match dims.next() {
            None if x.shape() == scale.shape() => 1,
            Some((d, (_, &1))) if x.ndim() == scale.ndim() && dims.next().is_none() => {
                x.shape()[d + 1..].iter().product()
            }
            _ => {
                return Err(B::configuration_error(
                    OP,
                    "expected a single reduced axis".into(),
                ))
            }
        }
    };
    let params = [index(n)?, index(rows)?, index(width)?, index(stride)?];
    let grid = |len| {
        DispatchGrid::covering_domain([len, 1, 1], Apply::WORKGROUP.map(|v| v as usize))
            .map_err(error)
    };
    let device = B::try_device().map_err(error)?;
    let kernels = if let Some(hit) = cache.get() {
        hit
    } else {
        let pair = EuclideanKernels {
            owner: device,
            coefficients: device.prepare(&Coefficients).map_err(error)?,
            apply: device.prepare(&Apply).map_err(error)?,
        };
        cache.get_or_init(|| pair)
    };
    if !std::ptr::eq(device, kernels.owner) {
        return Err(B::configuration_error(
            OP,
            "adjoint kernels belong to another device".into(),
        ));
    }
    let mut stream = device.stream().map_err(error)?;
    let mut factors = Tensor::<T, B>::zeros_on([rows, 4], backend)?;
    let mut output = Tensor::<T, B>::zeros_on(x.shape_cloned(), backend)?;
    stream
        .encode(
            &kernels.coefficients,
            &[
                Binding::read(B::buffer(scale.storage())),
                Binding::read(B::buffer(sum.storage())),
                Binding::read(B::buffer(g.storage())),
                Binding::read_write(B::buffer(factors.storage_mut()?)),
            ],
            &params,
            grid(rows)?,
        )
        .map_err(error)?;
    stream
        .encode(
            &kernels.apply,
            &[
                Binding::read(B::buffer(x.storage())),
                Binding::read(B::buffer(factors.storage())),
                Binding::read_write(B::buffer(output.storage_mut()?)),
            ],
            &params,
            grid(n)?,
        )
        .map_err(error)?;
    stream.submit().map_err(error)?;
    Ok(output)
}
