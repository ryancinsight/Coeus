use super::CatProvider;
use crate::{layout::ranked, HephaestusProvider};
use coeus_core::{Layout, Scalar};
use hephaestus_core::{CatOps, ComputeDevice, HephaestusError, StridedView};

type Buffer<P, T> = <<P as HephaestusProvider>::Device as ComputeDevice>::Buffer<T>;

fn ranked_layout<const N: usize>(layout: &Layout) -> hephaestus_core::Result<leto::Layout<N>> {
    ranked::<N>("cat", layout).map_err(|source| HephaestusError::InvalidConfiguration {
        message: source.to_string(),
    })
}

fn cat_rank<P, T, const N: usize>(
    inputs: &[(&Buffer<P, T>, &Layout)],
    axis: usize,
    out_layout: &Layout,
) -> hephaestus_core::Result<Buffer<P, T>>
where
    P: CatProvider<T>,
    T: Scalar,
{
    if inputs.is_empty() {
        return Err(HephaestusError::InvalidConfiguration {
            message: "device cat requires at least one input".to_owned(),
        });
    }
    if axis >= N {
        return Err(HephaestusError::InvalidConfiguration {
            message: format!("device cat axis {axis} out of range for rank {N}"),
        });
    }
    let out_ranked = ranked_layout::<N>(out_layout)?;
    let in_ranked: Vec<leto::Layout<N>> = inputs
        .iter()
        .map(|(_, l)| ranked_layout::<N>(l))
        .collect::<hephaestus_core::Result<_>>()?;
    let mut axis_sum = 0usize;
    for (_, l) in inputs {
        if l.ndim() != N {
            return Err(HephaestusError::InvalidConfiguration {
                message: format!(
                    "device cat input rank {} does not match output rank {N}",
                    l.ndim()
                ),
            });
        }
        for d in 0..N {
            if d != axis && l.shape()[d] != out_layout.shape()[d] {
                return Err(HephaestusError::InvalidConfiguration {
                    message: format!(
                        "device cat shape mismatch on non-concat axis {d}: input {} != output {}",
                        l.shape()[d],
                        out_layout.shape()[d]
                    ),
                });
            }
        }
        axis_sum = axis_sum.checked_add(l.shape()[axis]).ok_or_else(|| {
            HephaestusError::InvalidConfiguration {
                message: "device cat axis extent overflows usize".to_owned(),
            }
        })?;
    }
    if axis_sum != out_layout.shape()[axis] {
        return Err(HephaestusError::InvalidConfiguration {
            message: format!(
                "device cat axis sum {axis_sum} does not match output extent {}",
                out_layout.shape()[axis]
            ),
        });
    }
    let device = P::try_device()?;
    let out_numel = out_layout.numel();
    if out_numel == 0 {
        return crate::storage::alloc_pooled_zeroed::<P, T>(device, 0, themis::MemoryTier::Device);
    }
    let output = crate::storage::alloc_pooled_uninitialized::<P, T>(
        device,
        out_numel,
        themis::MemoryTier::Device,
    )?;
    let views: Vec<StridedView<'_, Buffer<P, T>, N>> = inputs
        .iter()
        .zip(in_ranked.iter())
        .map(|((buf, _), layout)| StridedView::new(*buf, layout))
        .collect();
    let ops = P::Operations::default();
    ops.cat_into::<N>(device, &views, axis, StridedView::new(&output, &out_ranked))?;
    Ok(output)
}

/// Concatenate strided device buffers along `axis` (ranks `1..=8`) via
/// `hephaestus_core::CatOps`.
///
/// # Errors
///
/// Returns a typed Hephaestus error for unsupported rank, layout conversion,
/// allocation, or dispatch failure.
pub fn cat<P, T>(
    inputs: &[(&Buffer<P, T>, &Layout)],
    axis: usize,
    out_layout: &Layout,
) -> hephaestus_core::Result<Buffer<P, T>>
where
    P: CatProvider<T>,
    T: Scalar,
{
    match out_layout.ndim() {
        1 => cat_rank::<P, T, 1>(inputs, axis, out_layout),
        2 => cat_rank::<P, T, 2>(inputs, axis, out_layout),
        3 => cat_rank::<P, T, 3>(inputs, axis, out_layout),
        4 => cat_rank::<P, T, 4>(inputs, axis, out_layout),
        5 => cat_rank::<P, T, 5>(inputs, axis, out_layout),
        6 => cat_rank::<P, T, 6>(inputs, axis, out_layout),
        7 => cat_rank::<P, T, 7>(inputs, axis, out_layout),
        8 => cat_rank::<P, T, 8>(inputs, axis, out_layout),
        rank => Err(HephaestusError::InvalidConfiguration {
            message: format!("device cat supports ranks 1..=8, got {rank}"),
        }),
    }
}
