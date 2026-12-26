use super::kernels::{
    eval_moh_weights_f16, execute_layer_attention_into, execute_lm_head_into,
    execute_moe_ffn_sparse, execute_quantized_swiglu_into, StepLayouts,
};
use super::looped::LoopedQ4FusedMetalLm;
use super::looped_adapter::MetalLoopAdapter;
use super::weights::{Q4Layer, QuantizedFfn};
use super::workspace::{hephaestus_core_err, LogitMode, Q4StepScratch, Q4Workspace};
use super::QuantKernel;
use coeus_metal::fused_q4::{
    AddOp, ComputeDevice, ElementwiseOps, EmbeddingOps, Layout, MetalBuffer, MetalElementwiseOps,
    MetalEmbeddingOps, MetalRmsNormOps, MulOp, RmsNormOps, StridedView,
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

        self.device
            .with_batch(|dev| {
                MetalEmbeddingOps::default().gather_into_unchecked(
                    dev,
                    &self.embed_tokens,
                    l.vocab,
                    l.d,
                    &scratch.token_ids,
                    &scratch.h_buf,
                )
            })
            .map_err(|e| e.to_string())?;

        for (i, layer) in self.prelude.iter().enumerate() {
            self.run_general_block::<K>(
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
            )?;
        }
        if self.config.use_prelude_injection {
            if let Some(ref pctx) = scratch.prelude_ctx_buf {
                self.device
                    .with_batch(|dev| {
                        MetalElementwiseOps::default().copy_strided_into::<2>(
                            dev,
                            StridedView::new(&scratch.h_buf, &l.md_2d),
                            StridedView::new(pctx, &l.md_2d),
                        )
                    })
                    .map_err(|e| e.to_string())?;
            }
        }

        let mut remain_rows = vec![1.0_f64; l.m];
        let mut cum_halt_rows = vec![0.0_f64; l.m];
        let mut halted_rows = vec![false; l.m];
        let mut has_weighted = false;
        let mut normed_f16 = vec![F16::from_f32(0.0); l.m * l.d];
        let mut normed_f32 = vec![0.0_f32; l.m * l.d];
        let mut executed_loops = 0usize;

        for r in 0..num_loops {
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
                self.run_general_block::<K>(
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
                )?;
            }
            executed_loops = r + 1;

            if use_mol_soft || use_mol_hard {
                let w_buf = scratch
                    .mol_weighted_buf
                    .as_ref()
                    .ok_or_else(|| "missing mol_weighted_buf".to_owned())?;
                if use_mol_soft {
                    let row_weights: Vec<F16> = if r + 1 == num_loops {
                        remain_rows
                            .iter()
                            .map(|&v| F16::from_f32(v as f32))
                            .collect()
                    } else {
                        self.download_final_normed(scratch, l, &mut normed_f16, &mut normed_f32)?;
                        let probs = self.mol_gates[r].eval_halt_probs(&normed_f32, l.m, l.d);
                        let mut wr = Vec::with_capacity(l.m);
                        for row in 0..l.m {
                            let w = remain_rows[row] * probs[row];
                            remain_rows[row] *= 1.0 - probs[row];
                            wr.push(F16::from_f32(w as f32));
                        }
                        wr
                    };
                    self.accumulate_mol_rows(scratch, l, w_buf, &row_weights, has_weighted)?;
                    has_weighted = true;
                } else if use_mol_hard {
                    let (row_weights, all_halted) = if r + 1 == num_loops {
                        let wr: Vec<F16> = (0..l.m)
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
                            .collect();
                        (wr, true)
                    } else {
                        self.download_final_normed(scratch, l, &mut normed_f16, &mut normed_f32)?;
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
                        let done = halted_rows.iter().all(|&h| h);
                        (wr, done)
                    };
                    self.accumulate_mol_rows(scratch, l, w_buf, &row_weights, has_weighted)?;
                    has_weighted = true;
                    if all_halted {
                        break;
                    }
                }
            }
        }

        if has_weighted {
            if let Some(ref w_buf) = scratch.mol_weighted_buf {
                self.device
                    .with_batch(|dev| {
                        MetalElementwiseOps::default().copy_strided_into::<2>(
                            dev,
                            StridedView::new(w_buf, &l.md_2d),
                            StridedView::new(&scratch.h_buf, &l.md_2d),
                        )
                    })
                    .map_err(|e| e.to_string())?;
            }
        }

        for (i, layer) in self.coda.iter().enumerate() {
            self.run_general_block::<K>(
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
            )?;
        }

        self.device
            .with_batch(|dev| {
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

    fn download_final_normed(
        &self,
        scratch: &Q4StepScratch,
        l: &StepLayouts,
        normed_f16: &mut [F16],
        normed_f32: &mut [f32],
    ) -> Result<(), String> {
        self.device
            .with_batch(|dev| {
                MetalRmsNormOps::default().rms_norm_into(
                    dev,
                    &scratch.h_buf,
                    &self.final_norm,
                    &scratch.normed_buf,
                    l.m,
                    l.d,
                    l.eps,
                )
            })
            .map_err(|e| e.to_string())?;
        self.device
            .download(&scratch.normed_buf, normed_f16)
            .map_err(|e| e.to_string())?;
        F16::widen_slice(normed_f16, normed_f32);
        Ok(())
    }

    fn accumulate_mol_scalar(
        &self,
        scratch: &Q4StepScratch,
        l: &StepLayouts,
        w_buf: &MetalBuffer<F16>,
        w_r: f32,
        has_weighted: bool,
    ) -> Result<(), String> {
        self.device
            .with_batch(|dev| {
                MetalElementwiseOps::default().scalar_into::<MulOp, 2>(
                    dev,
                    StridedView::new(&scratch.h_buf, &l.md_2d),
                    F16::from_f32(w_r),
                    StridedView::new(&scratch.proj_buf, &l.md_2d),
                )?;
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
            })
            .map_err(|e| e.to_string())
    }

    fn accumulate_mol_rows(
        &self,
        scratch: &Q4StepScratch,
        l: &StepLayouts,
        w_buf: &MetalBuffer<F16>,
        row_weights: &[F16],
        has_weighted: bool,
    ) -> Result<(), String> {
        if row_weights.len() == 1 {
            return self.accumulate_mol_scalar(
                scratch,
                l,
                w_buf,
                row_weights[0].to_f32(),
                has_weighted,
            );
        }
        let rw_buf = scratch
            .mol_row_weights_buf
            .as_ref()
            .ok_or_else(|| "missing mol_row_weights_buf".to_owned())?;
        self.device
            .write_buffer(rw_buf, row_weights)
            .map_err(|e| e.to_string())?;
        let rw_layout = Layout::try_new([l.m, l.d], [1, 0], 0).map_err(|e| e.to_string())?;
        self.device
            .with_batch(|dev| {
                MetalElementwiseOps::default().binary_into::<MulOp, 2>(
                    dev,
                    StridedView::new(&scratch.h_buf, &l.md_2d),
                    StridedView::new(rw_buf, &rw_layout),
                    StridedView::new(&scratch.proj_buf, &l.md_2d),
                )?;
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
            })
            .map_err(|e| e.to_string())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_general_block<K: QuantKernel>(
        &self,
        layer: &Q4Layer,
        cos_half: &MetalBuffer<F16>,
        sin_half: &MetalBuffer<F16>,
        k_cache: &MetalBuffer<F16>,
        v_cache: &MetalBuffer<F16>,
        scratch: &Q4StepScratch,
        l: &StepLayouts,
        pos_offset: usize,
        kv_stride: usize,
        kv_write_offset: usize,
        kv_len_after: usize,
        shared_kv_readonly: bool,
        adapter: Option<&MetalLoopAdapter>,
    ) -> Result<(), String> {
        if layer.moh.is_none() && matches!(layer.ffn, QuantizedFfn::Dense(_)) {
            return self
                .device
                .with_batch(|dev| {
                    Self::run_dense_block_in_batch::<K>(
                        dev,
                        &self.config.base,
                        layer,
                        cos_half,
                        sin_half,
                        k_cache,
                        v_cache,
                        scratch,
                        l,
                        pos_offset,
                        kv_stride,
                        kv_write_offset,
                        kv_len_after,
                        shared_kv_readonly,
                        adapter,
                    )
                })
                .map_err(|e| e.to_string());
        }

        self.device
            .with_batch(|dev| {
                if let Some(ad) = adapter {
                    if !ad.is_identity {
                        let prev = scratch
                            .loop_prev_buf
                            .as_ref()
                            .ok_or_else(|| hephaestus_core_err("missing loop_prev_buf"))?;
                        MetalElementwiseOps::default().copy_strided_into::<2>(
                            dev,
                            StridedView::new(&scratch.h_buf, &l.md_2d),
                            StridedView::new(prev, &l.md_2d),
                        )?;
                    }
                }
                MetalRmsNormOps::default().rms_norm_into(
                    dev,
                    &scratch.h_buf,
                    &layer.in_norm,
                    &scratch.normed_buf,
                    l.m,
                    l.d,
                    l.eps,
                )
            })
            .map_err(|e| e.to_string())?;

        let apply_moh = if let Some(ref moh) = layer.moh {
            let mut normed_f16 = vec![F16::from_f32(0.0); l.m * l.d];
            let mut normed_f32 = vec![0.0_f32; l.m * l.d];
            self.device
                .download(&scratch.normed_buf, &mut normed_f16)
                .map_err(|e| e.to_string())?;
            F16::widen_slice(&normed_f16, &mut normed_f32);
            let w_f16 = eval_moh_weights_f16(moh, &normed_f32, l.m, l.d);
            let mbuf = scratch
                .moh_weights_buf
                .as_ref()
                .ok_or_else(|| "missing moh_weights_buf".to_owned())?;
            self.device
                .write_buffer(mbuf, &w_f16)
                .map_err(|e| e.to_string())?;
            true
        } else {
            false
        };

        self.device
            .with_batch(|dev| {
                execute_layer_attention_into::<K>(
                    dev,
                    &self.config.base,
                    layer,
                    cos_half,
                    sin_half,
                    k_cache,
                    v_cache,
                    scratch,
                    l,
                    pos_offset,
                    kv_stride,
                    kv_write_offset,
                    kv_len_after,
                    shared_kv_readonly,
                    apply_moh,
                )?;
                MetalRmsNormOps::default().rms_norm_residual_into(
                    dev,
                    &scratch.h_buf,
                    &scratch.proj_buf,
                    &layer.post_norm,
                    &scratch.h_buf,
                    &scratch.normed_buf,
                    l.m,
                    l.d,
                    l.eps,
                )
            })
            .map_err(|e| e.to_string())?;

        match &layer.ffn {
            QuantizedFfn::Dense(swiglu) => self
                .device
                .with_batch(|dev| {
                    let mlp_buf = scratch.mlp_buf_for(swiglu.inter)?;
                    execute_quantized_swiglu_into::<K>(
                        dev,
                        swiglu,
                        &scratch.normed_buf,
                        mlp_buf,
                        &scratch.proj_buf,
                        l.m,
                        l.d,
                    )?;
                    MetalElementwiseOps::default().binary_update_inplace_into::<AddOp, 2>(
                        dev,
                        StridedView::new(&scratch.h_buf, &l.md_2d),
                        StridedView::new(&scratch.proj_buf, &l.md_2d),
                    )?;
                    if let Some(ad) = adapter {
                        ad.apply_into(dev, scratch, l)?;
                    }
                    Ok(())
                })
                .map_err(|e| e.to_string()),
            QuantizedFfn::Moe(moe) => {
                execute_moe_ffn_sparse::<K>(self.device, moe, scratch, l)?;
                self.device
                    .with_batch(|dev| {
                        MetalElementwiseOps::default().binary_update_inplace_into::<AddOp, 2>(
                            dev,
                            StridedView::new(&scratch.h_buf, &l.md_2d),
                            StridedView::new(&scratch.proj_buf, &l.md_2d),
                        )?;
                        if let Some(ad) = adapter {
                            ad.apply_into(dev, scratch, l)?;
                        }
                        Ok(())
                    })
                    .map_err(|e| e.to_string())
            }
        }
    }
}
