use super::kernels::StepLayouts;
use super::weights::LmHeadStorage;
use super::workspace::{hephaestus_core_err, LogitMode, Q4StepScratch, Q4Workspace, StepOutput};
use super::QuantKernel;
use coeus_metal::fused_q4::{
    ArgReduceOps, ComputeDevice, DenseProductOps, ElementwiseOps, HephaestusError,
    MetalArgReduceOps, MetalBuffer, MetalDenseProductOps, MetalDevice, MetalElementwiseOps,
    StridedView,
};
use eunomia::F16;

/// Dispatch final LM head + optional on-device greedy argmax inside `dev.with_batch`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn execute_lm_head_into<K: QuantKernel>(
    dev: &MetalDevice,
    embed_tokens: &MetalBuffer<F16>,
    lm_head: &LmHeadStorage,
    scratch: &Q4StepScratch,
    last_normed_buf: &MetalBuffer<F16>,
    last_logits_buf: &MetalBuffer<F16>,
    last_argmax_buf: &MetalBuffer<u32>,
    l: &StepLayouts,
    mode: &LogitMode,
) -> Result<(), HephaestusError> {
    match *mode {
        LogitMode::None => Ok(()),
        LogitMode::LastTokenOnly { greedy } => {
            let head_in = if let Some((ref src_l, ref dst_l)) = l.last_row {
                MetalElementwiseOps::default().copy_strided_into::<2>(
                    dev,
                    StridedView::new(&scratch.normed_buf, src_l),
                    StridedView::new(last_normed_buf, dst_l),
                )?;
                last_normed_buf
            } else {
                &scratch.normed_buf
            };
            match lm_head {
                LmHeadStorage::Quantized(qm) => {
                    K::lm_head_matmul_into(
                        dev,
                        head_in,
                        &qm.q,
                        &qm.sb,
                        last_logits_buf,
                        l.batch,
                        l.vocab,
                        l.d,
                    )?;
                }
                LmHeadStorage::F16Tied => {
                    MetalDenseProductOps::default().matmul_into(
                        dev,
                        StridedView::new(head_in, &l.head_in_batch),
                        StridedView::new(embed_tokens, &l.head_w_t),
                        StridedView::new(last_logits_buf, &l.last_logits),
                    )?;
                }
                LmHeadStorage::F16Separate(ref head_w) => {
                    MetalDenseProductOps::default().matmul_into(
                        dev,
                        StridedView::new(head_in, &l.head_in_batch),
                        StridedView::new(head_w, &l.head_w_t),
                        StridedView::new(last_logits_buf, &l.last_logits),
                    )?;
                }
            }
            if greedy {
                MetalArgReduceOps::default().argmax_axis_into(
                    dev,
                    StridedView::new(last_logits_buf, &l.last_logits),
                    1,
                    StridedView::new(last_argmax_buf, &l.last_argmax),
                )?;
            }
            Ok(())
        }
        LogitMode::AllTokensGreedy | LogitMode::AllTokensLogits => {
            let lbuf = scratch
                .logits_buf
                .as_ref()
                .ok_or_else(|| hephaestus_core_err("missing logits_buf for AllTokens"))?;
            match lm_head {
                LmHeadStorage::Quantized(qm) => {
                    K::lm_head_matmul_into(
                        dev,
                        &scratch.normed_buf,
                        &qm.q,
                        &qm.sb,
                        lbuf,
                        l.m,
                        l.vocab,
                        l.d,
                    )?;
                }
                LmHeadStorage::F16Tied => {
                    MetalDenseProductOps::default().matmul_into(
                        dev,
                        StridedView::new(&scratch.normed_buf, &l.head_in_all),
                        StridedView::new(embed_tokens, &l.head_w_t),
                        StridedView::new(lbuf, &l.all_logits),
                    )?;
                }
                LmHeadStorage::F16Separate(ref head_w) => {
                    MetalDenseProductOps::default().matmul_into(
                        dev,
                        StridedView::new(&scratch.normed_buf, &l.head_in_all),
                        StridedView::new(head_w, &l.head_w_t),
                        StridedView::new(lbuf, &l.all_logits),
                    )?;
                }
            }
            if matches!(*mode, LogitMode::AllTokensGreedy) {
                let abuf = scratch
                    .argmax_buf
                    .as_ref()
                    .ok_or_else(|| hephaestus_core_err("missing argmax_buf for AllTokensGreedy"))?;
                MetalArgReduceOps::default().argmax_axis_into(
                    dev,
                    StridedView::new(lbuf, &l.all_logits),
                    1,
                    StridedView::new(abuf, &l.all_argmax),
                )
            } else {
                Ok(())
            }
        }
    }
}

/// Download logits or argmax output matching `mode` after `execute_lm_head_into`.
pub(crate) fn download_step_output(
    device: &MetalDevice,
    ws: &Q4Workspace,
    seq_len: usize,
    m: usize,
    vocab: usize,
    mode: &LogitMode,
) -> Result<StepOutput, String> {
    match *mode {
        LogitMode::None => Ok(StepOutput::None),
        LogitMode::LastTokenOnly { greedy: true } => {
            let mut out = vec![0_u32; ws.batch];
            device
                .download(&ws.last_argmax_buf, &mut out)
                .map_err(|e| e.to_string())?;
            Ok(StepOutput::Argmax(out))
        }
        LogitMode::LastTokenOnly { greedy: false } => {
            let mut out = vec![F16::from_f32(0.0); ws.batch * vocab];
            device
                .download(&ws.last_logits_buf, &mut out)
                .map_err(|e| e.to_string())?;
            Ok(StepOutput::Logits(out))
        }
        LogitMode::AllTokensGreedy => {
            let abuf = ws.scratch_by_seq[seq_len]
                .as_ref()
                .and_then(|s| s.argmax_buf.as_ref())
                .ok_or_else(|| "missing argmax_buf after AllTokensGreedy".to_owned())?;
            let mut out = vec![0_u32; m];
            device.download(abuf, &mut out).map_err(|e| e.to_string())?;
            Ok(StepOutput::Argmax(out))
        }
        LogitMode::AllTokensLogits => {
            let lbuf = ws.scratch_by_seq[seq_len]
                .as_ref()
                .and_then(|s| s.logits_buf.as_ref())
                .ok_or_else(|| "missing logits_buf after AllTokensLogits".to_owned())?;
            let mut out = vec![F16::from_f32(0.0); m * vocab];
            device.download(lbuf, &mut out).map_err(|e| e.to_string())?;
            Ok(StepOutput::Logits(out))
        }
    }
}

/// Download logits or argmax output directly into reusable host staging buffers on `ws`
/// (zero heap allocations in steady state), returning the valid element count.
pub(crate) fn download_step_output_into(
    device: &MetalDevice,
    ws: &mut Q4Workspace,
    seq_len: usize,
    m: usize,
    vocab: usize,
    mode: &LogitMode,
) -> Result<usize, String> {
    match *mode {
        LogitMode::None => Ok(0),
        LogitMode::LastTokenOnly { greedy: true } => {
            let n = ws.batch;
            if ws.host_argmax_u32.len() < n {
                ws.host_argmax_u32.resize(n, 0);
            }
            device
                .download(&ws.last_argmax_buf, &mut ws.host_argmax_u32[..n])
                .map_err(|e| e.to_string())?;
            Ok(n)
        }
        LogitMode::LastTokenOnly { greedy: false } => {
            let n = ws.batch * vocab;
            if ws.host_logits_f16.len() < n {
                ws.host_logits_f16.resize(n, F16::from_f32(0.0));
            }
            device
                .download(&ws.last_logits_buf, &mut ws.host_logits_f16[..n])
                .map_err(|e| e.to_string())?;
            Ok(n)
        }
        LogitMode::AllTokensGreedy => {
            let abuf = ws.scratch_by_seq[seq_len]
                .as_ref()
                .and_then(|s| s.argmax_buf.as_ref())
                .ok_or_else(|| "missing argmax_buf after AllTokensGreedy".to_owned())?;
            if ws.host_argmax_u32.len() < m {
                ws.host_argmax_u32.resize(m, 0);
            }
            device
                .download(abuf, &mut ws.host_argmax_u32[..m])
                .map_err(|e| e.to_string())?;
            Ok(m)
        }
        LogitMode::AllTokensLogits => {
            let lbuf = ws.scratch_by_seq[seq_len]
                .as_ref()
                .and_then(|s| s.logits_buf.as_ref())
                .ok_or_else(|| "missing logits_buf after AllTokensLogits".to_owned())?;
            let n = m * vocab;
            if ws.host_logits_f16.len() < n {
                ws.host_logits_f16.resize(n, F16::from_f32(0.0));
            }
            device
                .download(lbuf, &mut ws.host_logits_f16[..n])
                .map_err(|e| e.to_string())?;
            Ok(n)
        }
    }
}
