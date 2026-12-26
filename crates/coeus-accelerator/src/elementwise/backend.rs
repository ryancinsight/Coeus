//! Hephaestus backend implementations for elementwise operations.

use super::provider::{ElementwiseProvider, ScalarPowerProvider};
use crate::{
    backend::{HephaestusBackend, HephaestusProvider},
    error::HephaestusBackendError,
    layout::ranked,
    reduction::RankedOperand,
    storage::{alloc_pooled_uninitialized, HephaestusStorage},
};
use coeus_core::{BackendError, Float, Layout, Scalar, Storage, StorageMut};
use coeus_ops::{BinaryOp, ElementwiseOps, ScalarPowerOps, UnaryOp};
use hephaestus_core::{ComputeDevice, DeviceBuffer};

fn reject_broadcast_output(operation: &'static str, layout: &Layout) -> Result<(), BackendError> {
    if layout
        .shape()
        .iter()
        .zip(layout.strides())
        .any(|(&extent, &stride)| extent > 1 && stride == 0)
    {
        return Err(BackendError::Storage {
            operation,
            reason: "output layout cannot broadcast a dimension larger than one".to_owned(),
        });
    }
    Ok(())
}

impl<P> HephaestusBackend<P>
where
    P: HephaestusProvider,
{
    #[expect(
        clippy::too_many_arguments,
        reason = "dispatch preserves the common elementwise backend contract"
    )]
    fn dispatch_binary<T>(
        &self,
        operation: BinaryOp,
        lhs: &HephaestusStorage<P, T>,
        lhs_layout: &Layout,
        rhs: &HephaestusStorage<P, T>,
        rhs_layout: &Layout,
        output: &mut HephaestusStorage<P, T>,
        output_layout: &Layout,
    ) -> Result<(), P::Error>
    where
        P: ElementwiseProvider<T>,
        T: Scalar + leto_ops::Scalar,
    {
        reject_broadcast_output("elementwise_binary", output_layout).map_err(P::Error::from)?;
        let rank = lhs_layout
            .ndim()
            .max(rhs_layout.ndim())
            .max(output_layout.ndim());
        match rank {
            1 => self.dispatch_binary_rank::<T, 1>(
                operation,
                lhs,
                lhs_layout,
                rhs,
                rhs_layout,
                output,
                output_layout,
            ),
            2 => self.dispatch_binary_rank::<T, 2>(
                operation,
                lhs,
                lhs_layout,
                rhs,
                rhs_layout,
                output,
                output_layout,
            ),
            3 => self.dispatch_binary_rank::<T, 3>(
                operation,
                lhs,
                lhs_layout,
                rhs,
                rhs_layout,
                output,
                output_layout,
            ),
            4 => self.dispatch_binary_rank::<T, 4>(
                operation,
                lhs,
                lhs_layout,
                rhs,
                rhs_layout,
                output,
                output_layout,
            ),
            5 => self.dispatch_binary_rank::<T, 5>(
                operation,
                lhs,
                lhs_layout,
                rhs,
                rhs_layout,
                output,
                output_layout,
            ),
            6 => self.dispatch_binary_rank::<T, 6>(
                operation,
                lhs,
                lhs_layout,
                rhs,
                rhs_layout,
                output,
                output_layout,
            ),
            7 => self.dispatch_binary_rank::<T, 7>(
                operation,
                lhs,
                lhs_layout,
                rhs,
                rhs_layout,
                output,
                output_layout,
            ),
            8 => self.dispatch_binary_rank::<T, 8>(
                operation,
                lhs,
                lhs_layout,
                rhs,
                rhs_layout,
                output,
                output_layout,
            ),
            rank => Err(P::Error::from(BackendError::UnsupportedRank {
                operation: "elementwise_binary",
                rank,
                max_rank: 8,
            })),
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "dispatch preserves the common elementwise backend contract"
    )]
    fn dispatch_binary_rank<T, const N: usize>(
        &self,
        operation: BinaryOp,
        lhs: &HephaestusStorage<P, T>,
        lhs_layout: &Layout,
        rhs: &HephaestusStorage<P, T>,
        rhs_layout: &Layout,
        output: &mut HephaestusStorage<P, T>,
        output_layout: &Layout,
    ) -> Result<(), P::Error>
    where
        P: ElementwiseProvider<T>,
        T: Scalar + leto_ops::Scalar,
    {
        let lhs_layout = ranked::<N>("elementwise_binary", lhs_layout).map_err(P::Error::from)?;
        let rhs_layout = ranked::<N>("elementwise_binary", rhs_layout).map_err(P::Error::from)?;
        let output_layout =
            ranked::<N>("elementwise_binary", output_layout).map_err(P::Error::from)?;
        output.make_unique()?;
        let device = P::try_device().map_err(|source| {
            P::Error::from(HephaestusBackendError::device("elementwise_binary", source))
        })?;
        P::binary(
            device,
            operation,
            RankedOperand {
                buffer: lhs.buffer(),
                layout: &lhs_layout,
            },
            RankedOperand {
                buffer: rhs.buffer(),
                layout: &rhs_layout,
            },
            RankedOperand {
                buffer: output.buffer(),
                layout: &output_layout,
            },
        )
        .map_err(|source| {
            P::Error::from(HephaestusBackendError::device("elementwise_binary", source))
        })
    }

    fn dispatch_unary<T>(
        &self,
        operation: UnaryOp,
        input: &HephaestusStorage<P, T>,
        input_layout: &Layout,
        output: &mut HephaestusStorage<P, T>,
        output_layout: &Layout,
    ) -> Result<(), P::Error>
    where
        P: ElementwiseProvider<T>,
        T: Scalar + leto_ops::Scalar,
    {
        reject_broadcast_output("elementwise_unary", output_layout).map_err(P::Error::from)?;
        let rank = input_layout.ndim().max(output_layout.ndim());
        match rank {
            1 => self.dispatch_unary_rank::<T, 1>(
                operation,
                input,
                input_layout,
                output,
                output_layout,
            ),
            2 => self.dispatch_unary_rank::<T, 2>(
                operation,
                input,
                input_layout,
                output,
                output_layout,
            ),
            3 => self.dispatch_unary_rank::<T, 3>(
                operation,
                input,
                input_layout,
                output,
                output_layout,
            ),
            4 => self.dispatch_unary_rank::<T, 4>(
                operation,
                input,
                input_layout,
                output,
                output_layout,
            ),
            5 => self.dispatch_unary_rank::<T, 5>(
                operation,
                input,
                input_layout,
                output,
                output_layout,
            ),
            6 => self.dispatch_unary_rank::<T, 6>(
                operation,
                input,
                input_layout,
                output,
                output_layout,
            ),
            7 => self.dispatch_unary_rank::<T, 7>(
                operation,
                input,
                input_layout,
                output,
                output_layout,
            ),
            8 => self.dispatch_unary_rank::<T, 8>(
                operation,
                input,
                input_layout,
                output,
                output_layout,
            ),
            rank => Err(P::Error::from(BackendError::UnsupportedRank {
                operation: "elementwise_unary",
                rank,
                max_rank: 8,
            })),
        }
    }

    fn dispatch_unary_rank<T, const N: usize>(
        &self,
        operation: UnaryOp,
        input: &HephaestusStorage<P, T>,
        input_layout: &Layout,
        output: &mut HephaestusStorage<P, T>,
        output_layout: &Layout,
    ) -> Result<(), P::Error>
    where
        P: ElementwiseProvider<T>,
        T: Scalar + leto_ops::Scalar,
    {
        let input_layout =
            ranked::<N>("elementwise_unary", input_layout).map_err(P::Error::from)?;
        let output_layout =
            ranked::<N>("elementwise_unary", output_layout).map_err(P::Error::from)?;
        output.make_unique()?;
        let device = P::try_device().map_err(|source| {
            P::Error::from(HephaestusBackendError::device("elementwise_unary", source))
        })?;
        P::unary(
            device,
            operation,
            RankedOperand {
                buffer: input.buffer(),
                layout: &input_layout,
            },
            RankedOperand {
                buffer: output.buffer(),
                layout: &output_layout,
            },
        )
        .map_err(|source| {
            P::Error::from(HephaestusBackendError::device("elementwise_unary", source))
        })
    }

    fn dispatch_binary_update_inplace<T>(
        &self,
        operation: BinaryOp,
        destination: &mut HephaestusStorage<P, T>,
        destination_layout: &Layout,
        rhs: &HephaestusStorage<P, T>,
        rhs_layout: &Layout,
    ) -> Result<(), P::Error>
    where
        P: ElementwiseProvider<T>,
        T: Scalar + leto_ops::Scalar,
    {
        reject_broadcast_output("elementwise_binary_update", destination_layout)
            .map_err(P::Error::from)?;
        let rank = destination_layout.ndim().max(rhs_layout.ndim());
        match rank {
            0 | 1 => self.dispatch_binary_update_inplace_rank::<T, 1>(
                operation,
                destination,
                destination_layout,
                rhs,
                rhs_layout,
            ),
            2 => self.dispatch_binary_update_inplace_rank::<T, 2>(
                operation,
                destination,
                destination_layout,
                rhs,
                rhs_layout,
            ),
            3 => self.dispatch_binary_update_inplace_rank::<T, 3>(
                operation,
                destination,
                destination_layout,
                rhs,
                rhs_layout,
            ),
            4 => self.dispatch_binary_update_inplace_rank::<T, 4>(
                operation,
                destination,
                destination_layout,
                rhs,
                rhs_layout,
            ),
            5 => self.dispatch_binary_update_inplace_rank::<T, 5>(
                operation,
                destination,
                destination_layout,
                rhs,
                rhs_layout,
            ),
            6 => self.dispatch_binary_update_inplace_rank::<T, 6>(
                operation,
                destination,
                destination_layout,
                rhs,
                rhs_layout,
            ),
            7 => self.dispatch_binary_update_inplace_rank::<T, 7>(
                operation,
                destination,
                destination_layout,
                rhs,
                rhs_layout,
            ),
            8 => self.dispatch_binary_update_inplace_rank::<T, 8>(
                operation,
                destination,
                destination_layout,
                rhs,
                rhs_layout,
            ),
            rank => Err(P::Error::from(BackendError::UnsupportedRank {
                operation: "elementwise_binary_update",
                rank,
                max_rank: 8,
            })),
        }
    }

    fn dispatch_binary_update_inplace_rank<T, const N: usize>(
        &self,
        operation: BinaryOp,
        destination: &mut HephaestusStorage<P, T>,
        destination_layout: &Layout,
        rhs: &HephaestusStorage<P, T>,
        rhs_layout: &Layout,
    ) -> Result<(), P::Error>
    where
        P: ElementwiseProvider<T>,
        T: Scalar + leto_ops::Scalar,
    {
        let destination_layout =
            ranked::<N>("elementwise_binary_update", destination_layout).map_err(P::Error::from)?;
        let rhs_layout =
            ranked::<N>("elementwise_binary_update", rhs_layout).map_err(P::Error::from)?;
        let device = P::try_device().map_err(|source| {
            P::Error::from(HephaestusBackendError::device(
                "elementwise_binary_update",
                source,
            ))
        })?;
        if destination.allocation_id() == rhs.allocation_id()
            || core::ptr::eq(destination.buffer(), rhs.buffer())
        {
            let rhs_copy =
                alloc_pooled_uninitialized::<P, T>(device, rhs.buffer().len(), rhs.buffer().tier())
                    .map_err(|source| {
                        P::Error::from(HephaestusBackendError::device(
                            "elementwise_binary_update",
                            source,
                        ))
                    })?;
            device
                .copy_buffer(rhs.buffer(), &rhs_copy)
                .map_err(|source| {
                    P::Error::from(HephaestusBackendError::device(
                        "elementwise_binary_update",
                        source,
                    ))
                })?;
            return P::binary_update_inplace(
                device,
                operation,
                RankedOperand {
                    buffer: destination.buffer(),
                    layout: &destination_layout,
                },
                RankedOperand {
                    buffer: &rhs_copy,
                    layout: &rhs_layout,
                },
            )
            .map_err(|source| {
                P::Error::from(HephaestusBackendError::device(
                    "elementwise_binary_update",
                    source,
                ))
            });
        }
        P::binary_update_inplace(
            device,
            operation,
            RankedOperand {
                buffer: destination.buffer(),
                layout: &destination_layout,
            },
            RankedOperand {
                buffer: rhs.buffer(),
                layout: &rhs_layout,
            },
        )
        .map_err(|source| {
            P::Error::from(HephaestusBackendError::device(
                "elementwise_binary_update",
                source,
            ))
        })
    }

    fn dispatch_copy_strided<T>(
        &self,
        src: &HephaestusStorage<P, T>,
        src_layout: &Layout,
        dst: &mut HephaestusStorage<P, T>,
        dst_layout: &Layout,
    ) -> Result<(), P::Error>
    where
        P: ElementwiseProvider<T>,
        T: Scalar + leto_ops::Scalar,
    {
        reject_broadcast_output("copy_into_strided_storage", dst_layout).map_err(P::Error::from)?;
        let rank = src_layout.ndim().max(dst_layout.ndim());
        match rank {
            0 | 1 => self.dispatch_copy_strided_rank::<T, 1>(src, src_layout, dst, dst_layout),
            2 => self.dispatch_copy_strided_rank::<T, 2>(src, src_layout, dst, dst_layout),
            3 => self.dispatch_copy_strided_rank::<T, 3>(src, src_layout, dst, dst_layout),
            4 => self.dispatch_copy_strided_rank::<T, 4>(src, src_layout, dst, dst_layout),
            5 => self.dispatch_copy_strided_rank::<T, 5>(src, src_layout, dst, dst_layout),
            6 => self.dispatch_copy_strided_rank::<T, 6>(src, src_layout, dst, dst_layout),
            7 => self.dispatch_copy_strided_rank::<T, 7>(src, src_layout, dst, dst_layout),
            8 => self.dispatch_copy_strided_rank::<T, 8>(src, src_layout, dst, dst_layout),
            rank => Err(P::Error::from(BackendError::UnsupportedRank {
                operation: "copy_into_strided_storage",
                rank,
                max_rank: 8,
            })),
        }
    }

    fn dispatch_copy_strided_rank<T, const N: usize>(
        &self,
        src: &HephaestusStorage<P, T>,
        src_layout: &Layout,
        dst: &mut HephaestusStorage<P, T>,
        dst_layout: &Layout,
    ) -> Result<(), P::Error>
    where
        P: ElementwiseProvider<T>,
        T: Scalar + leto_ops::Scalar,
    {
        let src_layout =
            ranked::<N>("copy_into_strided_storage", src_layout).map_err(P::Error::from)?;
        let dst_layout =
            ranked::<N>("copy_into_strided_storage", dst_layout).map_err(P::Error::from)?;
        dst.make_unique()?;
        let device = P::try_device().map_err(|source| {
            P::Error::from(HephaestusBackendError::device(
                "copy_into_strided_storage",
                source,
            ))
        })?;
        if dst.allocation_id() == src.allocation_id() || core::ptr::eq(dst.buffer(), src.buffer()) {
            let src_copy =
                alloc_pooled_uninitialized::<P, T>(device, src.buffer().len(), src.buffer().tier())
                    .map_err(|source| {
                        P::Error::from(HephaestusBackendError::device(
                            "copy_into_strided_storage",
                            source,
                        ))
                    })?;
            device
                .copy_buffer(src.buffer(), &src_copy)
                .map_err(|source| {
                    P::Error::from(HephaestusBackendError::device(
                        "copy_into_strided_storage",
                        source,
                    ))
                })?;
            return P::copy_strided(
                device,
                RankedOperand {
                    buffer: &src_copy,
                    layout: &src_layout,
                },
                RankedOperand {
                    buffer: dst.buffer(),
                    layout: &dst_layout,
                },
            )
            .map_err(|source| {
                P::Error::from(HephaestusBackendError::device(
                    "copy_into_strided_storage",
                    source,
                ))
            });
        }
        P::copy_strided(
            device,
            RankedOperand {
                buffer: src.buffer(),
                layout: &src_layout,
            },
            RankedOperand {
                buffer: dst.buffer(),
                layout: &dst_layout,
            },
        )
        .map_err(|source| {
            P::Error::from(HephaestusBackendError::device(
                "copy_into_strided_storage",
                source,
            ))
        })
    }
}

// SAFETY: Overwrite methods initialize every logical output on success; accumulation methods require initialized outputs.
unsafe impl<P, T> ScalarPowerOps<T> for HephaestusBackend<P>
where
    P: ScalarPowerProvider<T>,
    T: Float + leto_ops::Scalar,
{
    fn elementwise_pow_scalar(
        &self,
        input: &Self::DeviceBuffer<T>,
        input_layout: &Layout,
        exponent: T,
        output: &mut Self::DeviceBuffer<T>,
        output_layout: &Layout,
    ) -> Result<(), Self::Error> {
        reject_broadcast_output("elementwise scalar power", output_layout)?;
        let rank = input_layout.ndim().max(output_layout.ndim());
        match rank {
            1 => self.dispatch_scalar_power_rank::<T, 1>(
                input,
                input_layout,
                exponent,
                output,
                output_layout,
            ),
            2 => self.dispatch_scalar_power_rank::<T, 2>(
                input,
                input_layout,
                exponent,
                output,
                output_layout,
            ),
            3 => self.dispatch_scalar_power_rank::<T, 3>(
                input,
                input_layout,
                exponent,
                output,
                output_layout,
            ),
            4 => self.dispatch_scalar_power_rank::<T, 4>(
                input,
                input_layout,
                exponent,
                output,
                output_layout,
            ),
            5 => self.dispatch_scalar_power_rank::<T, 5>(
                input,
                input_layout,
                exponent,
                output,
                output_layout,
            ),
            6 => self.dispatch_scalar_power_rank::<T, 6>(
                input,
                input_layout,
                exponent,
                output,
                output_layout,
            ),
            7 => self.dispatch_scalar_power_rank::<T, 7>(
                input,
                input_layout,
                exponent,
                output,
                output_layout,
            ),
            8 => self.dispatch_scalar_power_rank::<T, 8>(
                input,
                input_layout,
                exponent,
                output,
                output_layout,
            ),
            rank => Err(P::Error::from(BackendError::UnsupportedRank {
                operation: "elementwise scalar power",
                rank,
                max_rank: 8,
            })),
        }
    }
}

impl<P> HephaestusBackend<P>
where
    P: HephaestusProvider,
{
    fn dispatch_scalar_power_rank<T, const N: usize>(
        &self,
        input: &HephaestusStorage<P, T>,
        input_layout: &Layout,
        exponent: T,
        output: &mut HephaestusStorage<P, T>,
        output_layout: &Layout,
    ) -> Result<(), P::Error>
    where
        P: ScalarPowerProvider<T>,
        T: Float + leto_ops::Scalar,
    {
        let input_layout =
            ranked::<N>("elementwise scalar power", input_layout).map_err(P::Error::from)?;
        let output_layout =
            ranked::<N>("elementwise scalar power", output_layout).map_err(P::Error::from)?;
        output.make_unique()?;
        let device = P::try_device().map_err(|source| {
            P::Error::from(HephaestusBackendError::device(
                "elementwise scalar power",
                source,
            ))
        })?;
        P::scalar_power(
            device,
            RankedOperand {
                buffer: input.buffer(),
                layout: &input_layout,
            },
            exponent,
            RankedOperand {
                buffer: output.buffer(),
                layout: &output_layout,
            },
        )
        .map_err(|source| {
            P::Error::from(HephaestusBackendError::device(
                "elementwise scalar power",
                source,
            ))
        })
    }
}

// SAFETY: Overwrite methods initialize every logical output on success; accumulation methods require initialized outputs.
unsafe impl<P, T> ElementwiseOps<T> for HephaestusBackend<P>
where
    P: ElementwiseProvider<T>,
    T: Scalar + leto_ops::Scalar,
{
    fn elementwise_binary(
        &self,
        operation: BinaryOp,
        lhs: &Self::DeviceBuffer<T>,
        lhs_layout: &Layout,
        rhs: &Self::DeviceBuffer<T>,
        rhs_layout: &Layout,
        output: &mut Self::DeviceBuffer<T>,
        output_layout: &Layout,
    ) -> Result<(), Self::Error> {
        self.dispatch_binary(
            operation,
            lhs,
            lhs_layout,
            rhs,
            rhs_layout,
            output,
            output_layout,
        )
    }

    fn elementwise_binary_update(
        &self,
        op: BinaryOp,
        destination: &mut Self::DeviceBuffer<T>,
        destination_layout: &Layout,
        rhs: &Self::DeviceBuffer<T>,
        rhs_layout: &Layout,
    ) -> Result<(), Self::Error> {
        let supports_inplace = matches!(
            op,
            BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul | BinaryOp::Div
        );
        if !supports_inplace
            || (destination_layout.is_contiguous()
                && destination_layout.offset() == 0
                && destination.len() == destination_layout.numel()
                && !destination.is_unique())
        {
            if destination_layout.is_contiguous()
                && destination_layout.offset() == 0
                && destination.len() == destination_layout.numel()
            {
                // SAFETY: Every element of `destination` is covered by the compact
                // offset-0 layout; `elementwise_binary` writes every element of
                // `out` without reading prior contents.
                let mut out = unsafe {
                    use coeus_core::ComputeBackend;
                    self.allocate(destination_layout.numel())?
                };
                self.elementwise_binary(
                    op,
                    destination,
                    destination_layout,
                    rhs,
                    rhs_layout,
                    &mut out,
                    destination_layout,
                )?;
                destination.generation().replaced_by(out.generation());
                *destination = out;
                return Ok(());
            }
            let source = destination.clone();
            let mut candidate = source.clone();
            candidate.make_unique()?;
            self.elementwise_binary(
                op,
                &source,
                destination_layout,
                rhs,
                rhs_layout,
                &mut candidate,
                destination_layout,
            )?;
            *destination = candidate;
            return Ok(());
        }
        destination.make_unique()?;
        self.dispatch_binary_update_inplace(op, destination, destination_layout, rhs, rhs_layout)
    }

    fn try_binary_update_inplace(
        &self,
        op: BinaryOp,
        destination: &mut Self::DeviceBuffer<T>,
        destination_layout: &Layout,
        rhs: &Self::DeviceBuffer<T>,
        rhs_layout: &Layout,
    ) -> Option<Result<(), Self::Error>> {
        if !matches!(
            op,
            BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul | BinaryOp::Div
        ) {
            return None;
        }
        Some(self.dispatch_binary_update_inplace(
            op,
            destination,
            destination_layout,
            rhs,
            rhs_layout,
        ))
    }

    fn copy_into_strided_storage(
        &self,
        src: &Self::DeviceBuffer<T>,
        src_layout: &Layout,
        dst: &mut Self::DeviceBuffer<T>,
        dst_layout: &Layout,
    ) -> Result<(), Self::Error> {
        self.dispatch_copy_strided(src, src_layout, dst, dst_layout)
    }

    fn elementwise_unary(
        &self,
        operation: UnaryOp,
        input: &Self::DeviceBuffer<T>,
        input_layout: &Layout,
        output: &mut Self::DeviceBuffer<T>,
        output_layout: &Layout,
    ) -> Result<(), Self::Error> {
        self.dispatch_unary(operation, input, input_layout, output, output_layout)
    }

    fn try_rms_norm_storage(
        &self,
        x: &Self::DeviceBuffer<T>,
        weight: &Self::DeviceBuffer<T>,
        rows: usize,
        hidden: usize,
        eps: f32,
    ) -> Option<Result<Self::DeviceBuffer<T>, Self::Error>> {
        P::try_rms_norm(x.buffer(), weight.buffer(), rows, hidden, eps).map(|res| {
            res.map(|buffer| {
                // SAFETY: `rms_norm_into` initializes all `rows * hidden`
                // output elements (or allocates zeroed length 0).
                unsafe { HephaestusStorage::from_buffer(buffer) }
            })
            .map_err(|source| P::Error::from(HephaestusBackendError::device("rms_norm", source)))
        })
    }

    fn try_rms_norm_offset_storage(
        &self,
        x: &Self::DeviceBuffer<T>,
        x_offset: usize,
        weight: &Self::DeviceBuffer<T>,
        rows: usize,
        hidden: usize,
        eps: f32,
    ) -> Option<Result<Self::DeviceBuffer<T>, Self::Error>> {
        P::try_rms_norm_offset(x.buffer(), x_offset, weight.buffer(), rows, hidden, eps).map(
            |res| {
                res.map(|buffer| {
                    // SAFETY: `rms_norm_offset_into` initializes all `rows * hidden`
                    // output elements (or allocates zeroed length 0).
                    unsafe { HephaestusStorage::from_buffer(buffer) }
                })
                .map_err(|source| {
                    P::Error::from(HephaestusBackendError::device("rms_norm_offset", source))
                })
            },
        )
    }

    fn try_swiglu_storage(
        &self,
        gate: &Self::DeviceBuffer<T>,
        up: &Self::DeviceBuffer<T>,
        len: usize,
    ) -> Option<Result<Self::DeviceBuffer<T>, Self::Error>> {
        P::try_swiglu(gate.buffer(), up.buffer(), len).map(|res| {
            res.map(|buffer| {
                // SAFETY: `swiglu_into` initializes all `len` output elements
                // (or allocates zeroed length 0).
                unsafe { HephaestusStorage::from_buffer(buffer) }
            })
            .map_err(|source| P::Error::from(HephaestusBackendError::device("swiglu", source)))
        })
    }

    fn try_flash_decode_storage(
        &self,
        q: &Self::DeviceBuffer<T>,
        k: &Self::DeviceBuffer<T>,
        v: &Self::DeviceBuffer<T>,
        params: coeus_ops::FlashDecodeParams,
    ) -> Option<Result<Self::DeviceBuffer<T>, Self::Error>> {
        let cfg = hephaestus_core::FlashDecodeConfig {
            batch: params.batch,
            n_q: params.n_q,
            n_kv: params.n_kv,
            d_head: params.d_head,
            kv_stride: params.kv_stride,
            kv_len: params.kv_len,
            scale: params.scale,
            window_size: params.window_size,
            num_sink_tokens: params.num_sink_tokens,
        };
        P::try_flash_decode(q.buffer(), k.buffer(), v.buffer(), cfg).map(|res| {
            res.map(|buffer| {
                // SAFETY: `flash_decode_into` initializes all `batch * n_q * d_head`
                // output elements (or allocates zeroed length 0).
                unsafe { HephaestusStorage::from_buffer(buffer) }
            })
            .map_err(|source| {
                P::Error::from(HephaestusBackendError::device("flash_decode", source))
            })
        })
    }

    fn try_flash_decode_paged_storage(
        &self,
        q: &Self::DeviceBuffer<T>,
        k_blocks: &Self::DeviceBuffer<T>,
        v_blocks: &Self::DeviceBuffer<T>,
        block_indices: &Self::DeviceBuffer<u32>,
        params: coeus_ops::FlashDecodeParams,
        blocks_per_head: usize,
        block_size: usize,
        total_valid_tokens: usize,
    ) -> Option<Result<Self::DeviceBuffer<T>, Self::Error>> {
        let cfg = hephaestus_core::FlashDecodeConfig {
            batch: params.batch,
            n_q: params.n_q,
            n_kv: params.n_kv,
            d_head: params.d_head,
            kv_stride: params.kv_stride,
            kv_len: params.kv_len,
            scale: params.scale,
            window_size: params.window_size,
            num_sink_tokens: params.num_sink_tokens,
        };
        P::try_flash_decode_paged(
            q.buffer(),
            k_blocks.buffer(),
            v_blocks.buffer(),
            block_indices.buffer(),
            cfg,
            blocks_per_head,
            block_size,
            total_valid_tokens,
        )
        .map(|res| {
            res.map(|buffer| {
                // SAFETY: `flash_decode_paged_into` initializes all `batch * n_q * d_head`
                // output elements (or allocates zeroed length 0).
                unsafe { HephaestusStorage::from_buffer(buffer) }
            })
            .map_err(|source| {
                P::Error::from(HephaestusBackendError::device("flash_decode_paged", source))
            })
        })
    }

    fn try_flash_decode_two_tier_storage(
        &self,
        q: &Self::DeviceBuffer<T>,
        k1: &Self::DeviceBuffer<T>,
        v1: &Self::DeviceBuffer<T>,
        k2: &Self::DeviceBuffer<T>,
        v2: &Self::DeviceBuffer<T>,
        params: coeus_ops::FlashDecodeParams,
        kv2_stride: usize,
        kv2_len: usize,
    ) -> Option<Result<Self::DeviceBuffer<T>, Self::Error>> {
        let cfg = hephaestus_core::FlashDecodeConfig {
            batch: params.batch,
            n_q: params.n_q,
            n_kv: params.n_kv,
            d_head: params.d_head,
            kv_stride: params.kv_stride,
            kv_len: params.kv_len,
            scale: params.scale,
            window_size: params.window_size,
            num_sink_tokens: params.num_sink_tokens,
        };
        P::try_flash_decode_two_tier(
            q.buffer(),
            k1.buffer(),
            v1.buffer(),
            k2.buffer(),
            v2.buffer(),
            cfg,
            kv2_stride,
            kv2_len,
        )
        .map(|res| {
            res.map(|buffer| {
                // SAFETY: `flash_decode_two_tier_into` initializes all
                // `batch * n_q * d_head` output elements (or allocates zeroed
                // length 0).
                unsafe { HephaestusStorage::from_buffer(buffer) }
            })
            .map_err(|source| {
                P::Error::from(HephaestusBackendError::device(
                    "flash_decode_two_tier",
                    source,
                ))
            })
        })
    }

    fn try_flash_decode_paged_two_tier_storage(
        &self,
        q: &Self::DeviceBuffer<T>,
        k_blocks: &Self::DeviceBuffer<T>,
        v_blocks: &Self::DeviceBuffer<T>,
        block_indices: &Self::DeviceBuffer<u32>,
        k_tail: &Self::DeviceBuffer<T>,
        v_tail: &Self::DeviceBuffer<T>,
        params: coeus_ops::FlashDecodeParams,
        blocks_per_head: usize,
        block_size: usize,
        total_paged_tokens: usize,
        tail_stride: usize,
        tail_len: usize,
    ) -> Option<Result<Self::DeviceBuffer<T>, Self::Error>> {
        let cfg = hephaestus_core::FlashDecodeConfig {
            batch: params.batch,
            n_q: params.n_q,
            n_kv: params.n_kv,
            d_head: params.d_head,
            kv_stride: params.kv_stride,
            kv_len: params.kv_len,
            scale: params.scale,
            window_size: params.window_size,
            num_sink_tokens: params.num_sink_tokens,
        };
        P::try_flash_decode_paged_two_tier(
            q.buffer(),
            k_blocks.buffer(),
            v_blocks.buffer(),
            block_indices.buffer(),
            k_tail.buffer(),
            v_tail.buffer(),
            cfg,
            blocks_per_head,
            block_size,
            total_paged_tokens,
            tail_stride,
            tail_len,
        )
        .map(|res| {
            res.map(|buffer| {
                // SAFETY: `flash_decode_paged_two_tier_into` initializes all
                // `batch * n_q * d_head` output elements (or allocates zeroed
                // length 0).
                unsafe { HephaestusStorage::from_buffer(buffer) }
            })
            .map_err(|source| {
                P::Error::from(HephaestusBackendError::device(
                    "flash_decode_paged_two_tier",
                    source,
                ))
            })
        })
    }

    fn try_quest_select_blocks_storage(
        &self,
        q: &Self::DeviceBuffer<T>,
        k_min: &Self::DeviceBuffer<T>,
        k_max: &Self::DeviceBuffer<T>,
        params: coeus_ops::QuestSelectParams,
    ) -> Option<Result<Self::DeviceBuffer<u32>, Self::Error>> {
        let cfg = hephaestus_core::QuestSelectConfig {
            batch: params.batch,
            n_q: params.n_q,
            n_kv: params.n_kv,
            d_head: params.d_head,
            num_blocks: params.num_blocks,
            top_k_blocks: params.top_k_blocks,
            num_sink_blocks: params.num_sink_blocks,
            num_recent_blocks: params.num_recent_blocks,
            per_kv_head: params.per_kv_head,
        };
        P::try_quest_select_blocks(q.buffer(), k_min.buffer(), k_max.buffer(), cfg).map(|res| {
            res.map(|buffer| {
                // SAFETY: `quest_select_blocks_into` initializes all
                // `batch * n_kv * cfg.blocks_per_head()` output indices; empty
                // or zero-dimension no-op calls (`out_len == 0`, `batch == 0`,
                // `n_q == 0`, `n_kv == 0`, or `d_head == 0`) are zero-initialized
                // via `alloc_pooled_zeroed`.
                unsafe { HephaestusStorage::from_buffer(buffer) }
            })
            .map_err(|source| {
                P::Error::from(HephaestusBackendError::device(
                    "quest_select_blocks",
                    source,
                ))
            })
        })
    }

    fn try_quest_select_blocks_into_storage(
        &self,
        q: &Self::DeviceBuffer<T>,
        k_min: &Self::DeviceBuffer<T>,
        k_max: &Self::DeviceBuffer<T>,
        out_indices: &mut Self::DeviceBuffer<u32>,
        params: coeus_ops::QuestSelectParams,
    ) -> Option<Result<(), Self::Error>> {
        let cfg = hephaestus_core::QuestSelectConfig {
            batch: params.batch,
            n_q: params.n_q,
            n_kv: params.n_kv,
            d_head: params.d_head,
            num_blocks: params.num_blocks,
            top_k_blocks: params.top_k_blocks,
            num_sink_blocks: params.num_sink_blocks,
            num_recent_blocks: params.num_recent_blocks,
            per_kv_head: params.per_kv_head,
        };
        if let Err(err) = out_indices.make_unique() {
            return Some(Err(err));
        }
        P::try_quest_select_blocks_into(
            q.buffer(),
            k_min.buffer(),
            k_max.buffer(),
            out_indices.buffer(),
            cfg,
        )
        .map(|res| {
            res.map_err(|source| {
                P::Error::from(HephaestusBackendError::device(
                    "quest_select_blocks_into",
                    source,
                ))
            })
        })
    }

    fn try_invert_unit_lower_tri_storage(
        &self,
        a: &Self::DeviceBuffer<T>,
        batch: usize,
        n: usize,
    ) -> Option<Result<Self::DeviceBuffer<T>, Self::Error>> {
        P::try_invert_unit_lower_tri(a.buffer(), batch, n).map(|res| {
            res.map(|buffer| {
                // SAFETY: `invert_unit_lower_tri_into` initializes all
                // `batch * n * n` output elements; empty calls (`batch == 0`
                // or `n == 0`) return a zero-initialized length-0 buffer via
                // `alloc_pooled_zeroed`.
                unsafe { HephaestusStorage::from_buffer(buffer) }
            })
            .map_err(|source| {
                P::Error::from(HephaestusBackendError::device(
                    "invert_unit_lower_tri",
                    source,
                ))
            })
        })
    }

    fn try_rms_norm_residual_storage(
        &self,
        x: &Self::DeviceBuffer<T>,
        residual: &Self::DeviceBuffer<T>,
        weight: &Self::DeviceBuffer<T>,
        rows: usize,
        hidden: usize,
        eps: f32,
    ) -> Option<Result<(Self::DeviceBuffer<T>, Self::DeviceBuffer<T>), Self::Error>> {
        P::try_rms_norm_residual(
            x.buffer(),
            residual.buffer(),
            weight.buffer(),
            rows,
            hidden,
            eps,
        )
        .map(|res| {
            res.map(|(sum_buf, norm_buf)| {
                // SAFETY: `rms_norm_residual_into` initializes all `rows * hidden`
                // elements in both `sum_buf` and `norm_buf` (or returns empty zeroed buffers).
                unsafe {
                    (
                        HephaestusStorage::from_buffer(sum_buf),
                        HephaestusStorage::from_buffer(norm_buf),
                    )
                }
            })
            .map_err(|source| {
                P::Error::from(HephaestusBackendError::device("rms_norm_residual", source))
            })
        })
    }

    fn try_flash_decode_multi_query_storage(
        &self,
        q: &Self::DeviceBuffer<T>,
        k: &Self::DeviceBuffer<T>,
        v: &Self::DeviceBuffer<T>,
        params: coeus_ops::FlashDecodeParams,
        seq_q: usize,
    ) -> Option<Result<Self::DeviceBuffer<T>, Self::Error>> {
        let cfg = hephaestus_core::FlashDecodeConfig {
            batch: params.batch,
            n_q: params.n_q,
            n_kv: params.n_kv,
            d_head: params.d_head,
            kv_stride: params.kv_stride,
            kv_len: params.kv_len,
            scale: params.scale,
            window_size: params.window_size,
            num_sink_tokens: params.num_sink_tokens,
        };
        P::try_flash_decode_multi_query(q.buffer(), k.buffer(), v.buffer(), cfg, seq_q).map(|res| {
            res.map(|buffer| {
                // SAFETY: `flash_decode_multi_query_into` initializes all
                // `batch * n_q * seq_q * d_head` output elements (or returns an empty zeroed buffer).
                unsafe { HephaestusStorage::from_buffer(buffer) }
            })
            .map_err(|source| {
                P::Error::from(HephaestusBackendError::device(
                    "flash_decode_multi_query",
                    source,
                ))
            })
        })
    }

    fn try_q4_matmul_storage(
        &self,
        a: &Self::DeviceBuffer<T>,
        q_weights: &Self::DeviceBuffer<u32>,
        scales_biases: &Self::DeviceBuffer<u32>,
        m: usize,
        n: usize,
        k: usize,
    ) -> Option<Result<Self::DeviceBuffer<T>, Self::Error>> {
        P::try_q4_matmul(
            a.buffer(),
            q_weights.buffer(),
            scales_biases.buffer(),
            m,
            n,
            k,
        )
        .map(|res| {
            res.map(|buffer| {
                // SAFETY: `q4_matmul_into` initializes all `m * n` output elements
                // (or returns an empty zeroed buffer).
                unsafe { HephaestusStorage::from_buffer(buffer) }
            })
            .map_err(|source| P::Error::from(HephaestusBackendError::device("q4_matmul", source)))
        })
    }

    fn try_q4_gate_up_swiglu_storage(
        &self,
        a: &Self::DeviceBuffer<T>,
        gate_q: &Self::DeviceBuffer<u32>,
        gate_sb: &Self::DeviceBuffer<u32>,
        up_q: &Self::DeviceBuffer<u32>,
        up_sb: &Self::DeviceBuffer<u32>,
        m: usize,
        n: usize,
        k: usize,
    ) -> Option<Result<Self::DeviceBuffer<T>, Self::Error>> {
        P::try_q4_gate_up_swiglu(
            a.buffer(),
            gate_q.buffer(),
            gate_sb.buffer(),
            up_q.buffer(),
            up_sb.buffer(),
            m,
            n,
            k,
        )
        .map(|res| {
            res.map(|buffer| {
                // SAFETY: `q4_gate_up_swiglu_into` initializes all `m * n` output
                // elements (or returns an empty zeroed buffer).
                unsafe { HephaestusStorage::from_buffer(buffer) }
            })
            .map_err(|source| {
                P::Error::from(HephaestusBackendError::device("q4_gate_up_swiglu", source))
            })
        })
    }

    fn try_q8_matmul_storage(
        &self,
        a: &Self::DeviceBuffer<T>,
        q_weights: &Self::DeviceBuffer<u32>,
        scales_biases: &Self::DeviceBuffer<u32>,
        m: usize,
        n: usize,
        k: usize,
    ) -> Option<Result<Self::DeviceBuffer<T>, Self::Error>> {
        P::try_q8_matmul(
            a.buffer(),
            q_weights.buffer(),
            scales_biases.buffer(),
            m,
            n,
            k,
        )
        .map(|res| {
            res.map(|buffer| {
                // SAFETY: `q8_matmul_into` initializes all `m * n` output elements
                // (or returns an empty zeroed buffer).
                unsafe { HephaestusStorage::from_buffer(buffer) }
            })
            .map_err(|source| P::Error::from(HephaestusBackendError::device("q8_matmul", source)))
        })
    }

    fn try_q8_gate_up_swiglu_storage(
        &self,
        a: &Self::DeviceBuffer<T>,
        gate_q: &Self::DeviceBuffer<u32>,
        gate_sb: &Self::DeviceBuffer<u32>,
        up_q: &Self::DeviceBuffer<u32>,
        up_sb: &Self::DeviceBuffer<u32>,
        m: usize,
        n: usize,
        k: usize,
    ) -> Option<Result<Self::DeviceBuffer<T>, Self::Error>> {
        P::try_q8_gate_up_swiglu(
            a.buffer(),
            gate_q.buffer(),
            gate_sb.buffer(),
            up_q.buffer(),
            up_sb.buffer(),
            m,
            n,
            k,
        )
        .map(|res| {
            res.map(|buffer| {
                // SAFETY: `q8_gate_up_swiglu_into` initializes all `m * n` output
                // elements (or returns an empty zeroed buffer).
                unsafe { HephaestusStorage::from_buffer(buffer) }
            })
            .map_err(|source| {
                P::Error::from(HephaestusBackendError::device("q8_gate_up_swiglu", source))
            })
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{ranked, reject_broadcast_output};
    use coeus_core::{BackendError, Layout};

    #[test]
    fn output_broadcast_is_rejected_before_provider_dispatch() {
        let layout = Layout::from_shape_strides(vec![2, 3].into(), vec![0, 1].into(), 0);
        let error = reject_broadcast_output("elementwise_binary", &layout)
            .expect_err("broadcast output must be rejected");
        assert!(error.to_string().contains("output layout"));
    }

    #[test]
    fn rank_above_eight_is_rejected_as_typed_backend_error() {
        let layout = Layout::new([1, 1, 1, 1, 1, 1, 1, 1, 1].into());
        let error = match ranked::<8>("elementwise_binary", &layout) {
            Ok(_) => panic!("rank nine must be rejected"),
            Err(error) => error,
        };
        assert_eq!(
            error,
            BackendError::UnsupportedRank {
                operation: "elementwise_binary",
                rank: 9,
                max_rank: 8,
            }
        );
    }
}
