use super::kernels::{execute_lm_head_into, StepLayouts};
use super::looped::LoopedQ4FusedMetalLm;
use super::workspace::{hephaestus_core_err, LogitMode, Q4StepScratch, Q4Workspace};
use super::QuantKernel;
use coeus_metal::fused_q4::{
    AddOp, ComputeDevice, ElementwiseOps, EmbeddingOps, HephaestusError, Layout, MetalBuffer,
    MetalDevice, MetalElementwiseOps, MetalEmbeddingOps, MetalRmsNormOps, MulOp, RmsNormOps,
    StridedView,
};
use eunomia::F16;

impl LoopedQ4FusedMetalLm {
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub(super) fn run_general_pipeline<K: QuantKernel>(
        &self,
        ws: &Q4Workspace,
        seq_len: usize,
        l: &StepLayouts,
        cos_half: &MetalBuffer<F16>,
        sin_half: &MetalBuffer<F16>,
        rope_pos_offset: usize,
        kv_stride: usize,
        kv_write_offset: usize,
        kv_len_after: usize,
        mode: &LogitMode,
        use_mol_hard: bool,
        use_mol_soft: bool,
        bidirectional_block: bool,
    ) -> Result<usize, String> {
        let scratch = ws.scratch_by_seq[seq_len]
            .as_ref()
            .ok_or_else(|| "LoopedQ4 scratch missing".to_owned())?;
        let num_loops = self.config.num_loops;
        let shared_kv = self.config.shared_kv_across_loops;
        let core_base = self.prelude.len();
        let coda_base = if shared_kv {
            self.prelude.len() + self.core.len()
        } else {
            self.prelude.len() + num_loops * self.core.len()
        };
        let use_mol = use_mol_soft || use_mol_hard;
        let mol_w_buf = if use_mol {
            Some(
                scratch
                    .mol_weighted_buf
                    .as_ref()
                    .ok_or_else(|| "missing mol_weighted_buf".to_owned())?,
            )
        } else {
            None
        };

        let mut remain_rows = vec![1.0_f64; l.m];
        let mut cum_halt_rows = vec![0.0_f64; l.m];
        let mut halted_rows = vec![false; l.m];
        let mut all_halted = false;
        let mut has_weighted = false;
        let mut pending_row_weights: Option<Vec<F16>> = None;
        let mut normed_f16 = vec![F16::from_f32(0.0); l.m * l.d];
        let mut normed_f32 = vec![0.0_f32; l.m * l.d];
        let mut executed_loops = 0usize;

        for r in 0..num_loops {
            if all_halted {
                break;
            }
            let pending_ref = pending_row_weights.as_deref();
            let will_download_halt = use_mol && r + 1 < num_loops;

            // Submit at most 1 Metal command batch per executed loop (folding
            // embed+prelude on loop 0, pending MoL accumulation on loops > 0, and
            // trailing final_norm for halting-gate readback).
            self.device
                .with_batch(|dev| {
                    if r == 0 {
                        MetalEmbeddingOps::default().gather_into_unchecked(
                            dev,
                            &self.embed_tokens,
                            l.vocab,
                            l.d,
                            &scratch.token_ids,
                            &scratch.h_buf,
                        )?;
                        for (i, layer) in self.prelude.iter().enumerate() {
                            Self::run_block_in_batch::<K>(
                                dev,
                                &self.config.base,
                                layer,
                                cos_half,
                                sin_half,
                                &ws.k_caches[i],
                                &ws.v_caches[i],
                                scratch,
                                l,
                                rope_pos_offset,
                                kv_stride,
                                kv_write_offset,
                                kv_len_after,
                                false,
                                None,
                                bidirectional_block,
                            )?;
                        }
                        if self.config.use_prelude_injection {
                            if let Some(ref pctx) = scratch.prelude_ctx_buf {
                                MetalElementwiseOps::default().copy_strided_into::<2>(
                                    dev,
                                    StridedView::new(&scratch.h_buf, &l.md_2d),
                                    StridedView::new(pctx, &l.md_2d),
                                )?;
                            }
                        }
                    } else if let (Some(rw), Some(w_buf)) = (pending_ref, mol_w_buf) {
                        Self::encode_accumulate_mol_in_batch(
                            dev,
                            scratch,
                            l,
                            w_buf,
                            rw,
                            has_weighted,
                        )?;
                    }

                    for (b, layer) in self.core.iter().enumerate() {
                        let ad = &self.loop_adapters[r][b];
                        let (c_idx, readonly) = if shared_kv {
                            (core_base + b, r > 0)
                        } else {
                            (core_base + r * self.core.len() + b, false)
                        };
                        if ad.is_noop && readonly {
                            continue;
                        }
                        Self::run_block_in_batch::<K>(
                            dev,
                            &self.config.base,
                            layer,
                            cos_half,
                            sin_half,
                            &ws.k_caches[c_idx],
                            &ws.v_caches[c_idx],
                            scratch,
                            l,
                            rope_pos_offset,
                            kv_stride,
                            kv_write_offset,
                            kv_len_after,
                            readonly,
                            Some(ad),
                            bidirectional_block,
                        )?;
                    }

                    if will_download_halt {
                        MetalRmsNormOps::default().rms_norm_into(
                            dev,
                            &scratch.h_buf,
                            &self.final_norm,
                            &scratch.normed_buf,
                            l.m,
                            l.d,
                            l.eps,
                        )?;
                    }
                    Ok(())
                })
                .map_err(|e| e.to_string())?;

            if r > 0 && pending_row_weights.is_some() {
                has_weighted = true;
                pending_row_weights = None;
            }
            executed_loops = r + 1;

            if use_mol {
                let row_weights: Vec<F16> = if use_mol_soft {
                    if r + 1 == num_loops {
                        remain_rows
                            .iter()
                            .map(|&v| F16::from_f32(v as f32))
                            .collect()
                    } else {
                        self.device
                            .download(&scratch.normed_buf, &mut normed_f16)
                            .map_err(|e| e.to_string())?;
                        F16::widen_slice(&normed_f16, &mut normed_f32);
                        let probs = self.mol_gates[r].eval_halt_probs(&normed_f32, l.m, l.d);
                        let mut wr = Vec::with_capacity(l.m);
                        for row in 0..l.m {
                            let w = remain_rows[row] * probs[row];
                            remain_rows[row] *= 1.0 - probs[row];
                            wr.push(F16::from_f32(w as f32));
                        }
                        wr
                    }
                } else if r + 1 == num_loops {
                    all_halted = true;
                    (0..l.m)
                        .map(|row| {
                            if halted_rows[row] {
                                F16::from_f32(0.0)
                            } else {
                                halted_rows[row] = true;
                                let w = remain_rows[row];
                                remain_rows[row] = 0.0;
                                F16::from_f32(w as f32)
                            }
                        })
                        .collect()
                } else {
                    self.device
                        .download(&scratch.normed_buf, &mut normed_f16)
                        .map_err(|e| e.to_string())?;
                    F16::widen_slice(&normed_f16, &mut normed_f32);
                    let probs = self.mol_gates[r].eval_halt_probs(&normed_f32, l.m, l.d);
                    let mut wr = Vec::with_capacity(l.m);
                    for row in 0..l.m {
                        if halted_rows[row] {
                            wr.push(F16::from_f32(0.0));
                            continue;
                        }
                        cum_halt_rows[row] += remain_rows[row] * probs[row];
                        if r + 1 >= self.config.mol.min_loops
                            && cum_halt_rows[row] >= self.config.mol.exit_threshold
                        {
                            let w = remain_rows[row];
                            remain_rows[row] = 0.0;
                            halted_rows[row] = true;
                            wr.push(F16::from_f32(w as f32));
                        } else {
                            let w = remain_rows[row] * probs[row];
                            remain_rows[row] *= 1.0 - probs[row];
                            wr.push(F16::from_f32(w as f32));
                        }
                    }
                    all_halted = halted_rows.iter().all(|&h| h);
                    wr
                };

                if row_weights.len() > 1 {
                    let rw_buf = scratch
                        .mol_row_weights_buf
                        .as_ref()
                        .ok_or_else(|| "missing mol_row_weights_buf".to_owned())?;
                    self.device
                        .write_buffer(rw_buf, &row_weights)
                        .map_err(|e| e.to_string())?;
                }
                pending_row_weights = Some(row_weights);
            }
        }

        // Final batch: flush pending MoL accumulation, copy weighted hidden state,
        // run coda layers, final RMSNorm, and LM head.
        let pending_ref = pending_row_weights.as_deref();
        let will_have_weighted = has_weighted || (pending_ref.is_some() && mol_w_buf.is_some());
        self.device
            .with_batch(|dev| {
                if let (Some(rw), Some(w_buf)) = (pending_ref, mol_w_buf) {
                    Self::encode_accumulate_mol_in_batch(dev, scratch, l, w_buf, rw, has_weighted)?;
                }
                if will_have_weighted {
                    if let Some(w_buf) = mol_w_buf {
                        MetalElementwiseOps::default().copy_strided_into::<2>(
                            dev,
                            StridedView::new(w_buf, &l.md_2d),
                            StridedView::new(&scratch.h_buf, &l.md_2d),
                        )?;
                    }
                }
                for (i, layer) in self.coda.iter().enumerate() {
                    Self::run_block_in_batch::<K>(
                        dev,
                        &self.config.base,
                        layer,
                        cos_half,
                        sin_half,
                        &ws.k_caches[coda_base + i],
                        &ws.v_caches[coda_base + i],
                        scratch,
                        l,
                        rope_pos_offset,
                        kv_stride,
                        kv_write_offset,
                        kv_len_after,
                        false,
                        None,
                        bidirectional_block,
                    )?;
                }
                MetalRmsNormOps::default().rms_norm_into(
                    dev,
                    &scratch.h_buf,
                    &self.final_norm,
                    &scratch.normed_buf,
                    l.m,
                    l.d,
                    l.eps,
                )?;
                execute_lm_head_into::<K>(
                    dev,
                    &self.embed_tokens,
                    &self.lm_head,
                    scratch,
                    &ws.last_normed_buf,
                    &ws.last_logits_buf,
                    &ws.last_argmax_buf,
                    l,
                    mode,
                )
            })
            .map_err(|e| e.to_string())?;
        Ok(executed_loops)
    }

    /// Encode MoL row-weight accumulation into an open Metal batch.
    /// When `row_weights.len() > 1`, caller must have uploaded `row_weights` to
    /// `scratch.mol_row_weights_buf` before opening the batch.
    fn encode_accumulate_mol_in_batch(
        dev: &MetalDevice,
        scratch: &Q4StepScratch,
        l: &StepLayouts,
        w_buf: &MetalBuffer<F16>,
        row_weights: &[F16],
        has_weighted: bool,
    ) -> Result<(), HephaestusError> {
        if row_weights.len() == 1 {
            MetalElementwiseOps::default().scalar_into::<MulOp, 2>(
                dev,
                StridedView::new(&scratch.h_buf, &l.md_2d),
                row_weights[0],
                StridedView::new(&scratch.proj_buf, &l.md_2d),
            )?;
        } else {
            let rw_buf = scratch
                .mol_row_weights_buf
                .as_ref()
                .ok_or_else(|| hephaestus_core_err("missing mol_row_weights_buf"))?;
            let rw_layout = Layout::try_new([l.m, l.d], [1, 0], 0)
                .map_err(|e| hephaestus_core_err(&e.to_string()))?;
            MetalElementwiseOps::default().binary_into::<MulOp, 2>(
                dev,
                StridedView::new(&scratch.h_buf, &l.md_2d),
                StridedView::new(rw_buf, &rw_layout),
                StridedView::new(&scratch.proj_buf, &l.md_2d),
            )?;
        }
        if !has_weighted {
            MetalElementwiseOps::default().copy_strided_into::<2>(
                dev,
                StridedView::new(&scratch.proj_buf, &l.md_2d),
                StridedView::new(w_buf, &l.md_2d),
            )
        } else {
            MetalElementwiseOps::default().binary_update_inplace_into::<AddOp, 2>(
                dev,
                StridedView::new(w_buf, &l.md_2d),
                StridedView::new(&scratch.proj_buf, &l.md_2d),
            )
        }
    }
}
