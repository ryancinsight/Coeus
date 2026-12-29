use super::kernels::StepLayouts;
use super::weights::{tensor_to_f32_vec, to_f16_vec};
use super::workspace::{hephaestus_core_err, Q4StepScratch};
use super::Q4DecodeTelemetry;
use crate::generate::GenerationOutput;
use crate::looped::LoopStepAdapter;
use coeus_core::{Float, FloatElement, NumericElement};
use coeus_metal::fused_q4::{
    AddOp, Buffer, ComputeDevice, DenseProductOps, ElementwiseOps, HephaestusError, Layout,
    MetalBuffer, MetalDenseProductOps, MetalDevice, MetalElementwiseOps, MulOp, StridedView, SubOp,
};
use eunomia::F16;

/// Single-stream quantized looped generation output with MoL loop-exit histogram
/// and packing/cache/pool telemetry.
#[derive(Debug, Clone)]
pub struct LoopedQ4GenerationOutput {
    /// Generated tokens and prefill/decode timings.
    pub generation: GenerationOutput,
    /// Mean number of recurrent core loops executed per decode token.
    /// Zero-D2H `sparse_decode` reads an exact end-of-sequence device counter
    /// when `mol.enabled && exit_threshold < 1.0 && num_loops > 1` (otherwise `num_loops`).
    pub avg_loops_per_token: f64,
    /// Histogram of decode token exits indexed by 0-based loop index (`len == num_loops`).
    /// Zero-D2H `sparse_decode` derives exact exit counts from the end-of-sequence
    /// device counter when `mol.enabled && exit_threshold < 1.0 && num_loops > 1`.
    pub loop_exit_histogram: Vec<usize>,
    /// Packing, allocation, caching, and bandwidth telemetry.
    pub telemetry: Q4DecodeTelemetry,
}

/// Lockstep batched (`1 <= B <= 32`) quantized looped generation output.
#[derive(Debug, Clone)]
pub struct LoopedQ4BatchedOutput {
    /// Generated token IDs for each sequence in the batch.
    pub sequences: Vec<Vec<usize>>,
    /// Wall-clock batched prefill duration in milliseconds.
    pub prefill_ms: f64,
    /// Total incremental decode tokens generated across all `B` sequences.
    pub total_decode_tokens: usize,
    /// Wall-clock batched decode duration in milliseconds.
    pub decode_ms: f64,
    /// Aggregate decode throughput across all `B` sequences (`total_decode_tokens / decode_s`).
    pub aggregate_tok_per_sec: f64,
    /// Mean decode step latency in milliseconds.
    pub step_ms: f64,
    /// Mean loops executed per batched decode step.
    /// Zero-D2H `sparse_decode` reads an exact end-of-sequence device counter
    /// when `mol.enabled && exit_threshold < 1.0 && num_loops > 1` (otherwise `num_loops`).
    pub avg_loops_per_step: f64,
    /// Packing, allocation, caching, and bandwidth telemetry.
    pub telemetry: Q4DecodeTelemetry,
}

pub(crate) struct MetalLoopAdapter {
    pub(crate) residual_scale: f32,
    pub(crate) prelude_gate: f32,
    pub(crate) norm_bias_scale: Option<MetalBuffer<F16>>,
    /// `(a_t: [d, rank], b_t: [rank, d], rank)`
    pub(crate) loop_lora: Option<(MetalBuffer<F16>, MetalBuffer<F16>, usize)>,
    pub(crate) is_noop: bool,
    pub(crate) is_identity: bool,
}

impl MetalLoopAdapter {
    pub(crate) fn from_host<T, B>(
        dev: &MetalDevice,
        ad: &LoopStepAdapter<T, B>,
        d: usize,
        use_prelude_injection: bool,
    ) -> Result<Self, String>
    where
        T: Float + FloatElement + NumericElement,
        B: coeus_ops::BackendOps<T> + Default,
    {
        let residual_scale = tensor_to_f32_vec(&ad.residual_scale.tensor)?
            .first()
            .copied()
            .unwrap_or(1.0);
        let prelude_gate = if use_prelude_injection {
            match ad.prelude_gate {
                Some(ref g) => tensor_to_f32_vec(&g.tensor)?
                    .first()
                    .copied()
                    .unwrap_or(0.0),
                None => 0.0,
            }
        } else {
            0.0
        };
        let norm_bias_scale = match ad.norm_bias_scale {
            Some(ref s) => {
                let v = tensor_to_f32_vec(&s.tensor)?;
                let is_unit = v.iter().all(|&x| (x - 1.0).abs() < 1e-6);
                if is_unit {
                    None
                } else {
                    Some(dev.upload(&to_f16_vec(&v)).map_err(|e| e.to_string())?)
                }
            }
            None => None,
        };
        let loop_lora = match ad.loop_lora {
            Some((ref a, ref b)) => {
                let b_vec = tensor_to_f32_vec(&b.tensor)?;
                let is_zero = b_vec.iter().all(|&x| x.abs() < 1e-7);
                if is_zero {
                    None
                } else {
                    let a_vec = tensor_to_f32_vec(&a.tensor)?;
                    let rank = a.tensor.shape()[0];
                    // Transpose `A: [rank, d]` -> `A^T: [d, rank]` and `B: [d, rank]` -> `B^T: [rank, d]`.
                    let mut a_t = vec![F16::from_f32(0.0); d * rank];
                    for r in 0..rank {
                        for c in 0..d {
                            a_t[c * rank + r] = F16::from_f32(a_vec[r * d + c]);
                        }
                    }
                    let mut b_t = vec![F16::from_f32(0.0); rank * d];
                    for c in 0..d {
                        for r in 0..rank {
                            b_t[r * d + c] = F16::from_f32(b_vec[c * rank + r]);
                        }
                    }
                    let a_buf = dev.upload(&a_t).map_err(|e| e.to_string())?;
                    let b_buf = dev.upload(&b_t).map_err(|e| e.to_string())?;
                    Some((a_buf, b_buf, rank))
                }
            }
            None => None,
        };
        let has_extra =
            prelude_gate.abs() >= 1e-7 || norm_bias_scale.is_some() || loop_lora.is_some();
        let is_noop = residual_scale.abs() < 1e-7 && !has_extra;
        let is_identity = (residual_scale - 1.0).abs() < 1e-6 && !has_extra;
        Ok(Self {
            residual_scale,
            prelude_gate,
            norm_bias_scale,
            loop_lora,
            is_noop,
            is_identity,
        })
    }

    pub(crate) fn collect_raw<'a>(&'a self, out: &mut Vec<&'a Buffer>) {
        if let Some(ref s) = self.norm_bias_scale {
            out.push(s.wgpu_buffer().raw());
        }
        if let Some((ref a, ref b, _)) = self.loop_lora {
            out.push(a.wgpu_buffer().raw());
            out.push(b.wgpu_buffer().raw());
        }
    }

    /// Apply folded adapter specialization over `(loop_prev_buf, h_buf)` in-place into `h_buf`.
    pub(crate) fn apply_into(
        &self,
        dev: &MetalDevice,
        scratch: &Q4StepScratch,
        l: &StepLayouts,
    ) -> Result<(), HephaestusError> {
        if self.is_identity {
            return Ok(());
        }
        let prev = scratch
            .loop_prev_buf
            .as_ref()
            .ok_or_else(|| hephaestus_core_err("missing loop_prev_buf for LoopStepAdapter"))?;
        if (self.residual_scale - 1.0).abs() >= 1e-6 {
            MetalElementwiseOps::default().binary_into::<SubOp, 2>(
                dev,
                StridedView::new(&scratch.h_buf, &l.md_2d),
                StridedView::new(prev, &l.md_2d),
                StridedView::new(&scratch.proj_buf, &l.md_2d),
            )?;
            MetalElementwiseOps::default().scalar_into::<MulOp, 2>(
                dev,
                StridedView::new(&scratch.proj_buf, &l.md_2d),
                F16::from_f32(self.residual_scale),
                StridedView::new(&scratch.normed_buf, &l.md_2d),
            )?;
            MetalElementwiseOps::default().binary_into::<AddOp, 2>(
                dev,
                StridedView::new(prev, &l.md_2d),
                StridedView::new(&scratch.normed_buf, &l.md_2d),
                StridedView::new(&scratch.h_buf, &l.md_2d),
            )?;
        }
        if let Some((ref a_t, ref b_t, rank)) = self.loop_lora {
            let mid = scratch
                .lora_mid_buf
                .as_ref()
                .ok_or_else(|| hephaestus_core_err("missing lora_mid_buf for LoopStepAdapter"))?;
            let mid_layout = Layout::c_contiguous([l.m, rank])
                .map_err(|e| hephaestus_core_err(&e.to_string()))?;
            let a_layout = Layout::c_contiguous([l.d, rank])
                .map_err(|e| hephaestus_core_err(&e.to_string()))?;
            let b_layout = Layout::c_contiguous([rank, l.d])
                .map_err(|e| hephaestus_core_err(&e.to_string()))?;
            MetalDenseProductOps::default().matmul_into(
                dev,
                StridedView::new(prev, &l.md_2d),
                StridedView::new(a_t, &a_layout),
                StridedView::new(mid, &mid_layout),
            )?;
            MetalDenseProductOps::default().matmul_into(
                dev,
                StridedView::new(mid, &mid_layout),
                StridedView::new(b_t, &b_layout),
                StridedView::new(&scratch.proj_buf, &l.md_2d),
            )?;
            MetalElementwiseOps::default().binary_update_inplace_into::<AddOp, 2>(
                dev,
                StridedView::new(&scratch.h_buf, &l.md_2d),
                StridedView::new(&scratch.proj_buf, &l.md_2d),
            )?;
        }
        if self.prelude_gate.abs() >= 1e-7 {
            let pctx = scratch.prelude_ctx_buf.as_ref().ok_or_else(|| {
                hephaestus_core_err("missing prelude_ctx_buf for LoopStepAdapter")
            })?;
            MetalElementwiseOps::default().scalar_into::<MulOp, 2>(
                dev,
                StridedView::new(pctx, &l.md_2d),
                F16::from_f32(self.prelude_gate),
                StridedView::new(&scratch.proj_buf, &l.md_2d),
            )?;
            MetalElementwiseOps::default().binary_update_inplace_into::<AddOp, 2>(
                dev,
                StridedView::new(&scratch.h_buf, &l.md_2d),
                StridedView::new(&scratch.proj_buf, &l.md_2d),
            )?;
        }
        if let Some(ref nbs) = self.norm_bias_scale {
            let nbs_layout = Layout::try_new([l.m, l.d], [0, 1], 0)
                .map_err(|e| hephaestus_core_err(&e.to_string()))?;
            MetalElementwiseOps::default().binary_update_inplace_into::<MulOp, 2>(
                dev,
                StridedView::new(&scratch.h_buf, &l.md_2d),
                StridedView::new(nbs, &nbs_layout),
            )?;
        }
        Ok(())
    }
}

pub(crate) struct GpuScalarGateWeights {
    pub(crate) weight: MetalBuffer<f32>,
    pub(crate) bias: f32,
}

impl GpuScalarGateWeights {
    pub(crate) fn upload(dev: &MetalDevice, weight: &[f32], bias: f32) -> Result<Self, String> {
        let w = if weight.is_empty() {
            &[0.0_f32][..]
        } else {
            weight
        };
        Ok(Self {
            weight: dev.upload(w).map_err(|e| e.to_string())?,
            bias,
        })
    }

    pub(crate) fn collect_raw<'a>(&'a self, out: &mut Vec<&'a Buffer>) {
        out.push(self.weight.wgpu_buffer().raw());
    }
}

pub(crate) struct MetalMolGate {
    pub(crate) weight: Vec<f32>,
    pub(crate) bias: f32,
}

impl MetalMolGate {
    /// Evaluate per-row PonderNet halting probability `sigmoid(dot(normed_h[row], w) + b)`.
    pub(crate) fn eval_halt_probs(&self, normed_f32: &[f32], m: usize, d: usize) -> Vec<f64> {
        let mut probs = Vec::with_capacity(m);
        for row in 0..m {
            let x = &normed_f32[row * d..(row + 1) * d];
            let mut dot = f64::from(self.bias);
            for (&xv, &wv) in x.iter().zip(self.weight.iter()).take(d) {
                dot += f64::from(xv) * f64::from(wv);
            }
            probs.push(1.0 / (1.0 + (-dot).exp()));
        }
        probs
    }
}
