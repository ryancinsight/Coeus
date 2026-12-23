//! Sequence packing and gradient-accumulating distillation trainer with
//! LoRA Anchor-KL anti-forgetting regularization.

use crate::distill::{
    chunked_lm_head_distill_loss_and_grad, DivergenceSchedule, HybridDistillationConfig,
    TemperatureSchedule,
};
use crate::model::CausalLm;
use crate::tokenizer::EncodedConversation;
use coeus_autograd::{no_grad_guard, Parameter};
use coeus_core::FloatElement;
use coeus_optim::{AdamW, AdamWParamGroup, Optimizer, SchedulerStrategy, WarmupCosine};
use coeus_tensor::Tensor;

/// A single tokenized training sample with optional sparse top-K teacher targets.
#[derive(Debug, Clone)]
pub struct TrainingSample {
    /// Input token sequence `[0..L-1]`.
    pub input_ids: Vec<usize>,
    /// Next-token target sequence `[1..L]`.
    pub target_ids: Vec<usize>,
    /// Assistant-only loss mask of length `L-1`.
    pub assistant_mask: Vec<bool>,
    /// Optional sparse top-K teacher token IDs flattened `[(L-1) * k]`.
    pub teacher_top_ids: Option<Vec<u32>>,
    /// Optional sparse top-K teacher log-probs flattened `[(L-1) * k]`.
    pub teacher_top_logprobs: Option<Vec<f32>>,
    /// Top-K width when teacher logits are attached.
    pub top_k: usize,
    /// Optional temperature recorded when sparse teacher logits were cached.
    pub teacher_temperature: Option<f64>,
    /// Optional flag indicating whether sparse teacher logits were z-score standardized (LSKD).
    pub teacher_logit_standardized: Option<bool>,
}

impl TrainingSample {
    /// Construct a sequence-KD sample (black-box transcript, no teacher logits).
    #[must_use]
    pub fn from_encoded(encoded: EncodedConversation) -> Self {
        Self {
            input_ids: encoded.input_ids,
            target_ids: encoded.target_ids,
            assistant_mask: encoded.assistant_mask,
            teacher_top_ids: None,
            teacher_top_logprobs: None,
            top_k: 0,
            teacher_temperature: None,
            teacher_logit_standardized: None,
        }
    }
}

/// Chunks variable-length conversations into isolated [`TrainingSample`] windows
/// bounded by `max_seq_len` while preserving each window's natural length
/// (no right-padding).
#[derive(Debug, Clone)]
pub struct SequencePacker {
    /// Maximum window length per [`TrainingSample`].
    pub max_seq_len: usize,
    /// Padding token ID retained for API compatibility (unused because natural
    /// window lengths are preserved without right-padding).
    pub pad_token_id: usize,
}

impl SequencePacker {
    /// Pack/chunk encoded conversations into [`TrainingSample`] windows of length `<= max_seq_len`.
    ///
    /// Keeps each conversation isolated (never concatenating unrelated documents
    /// into a single causal sequence) so cross-document attention leakage cannot occur.
    /// Natural window lengths are preserved without right-padding so large
    /// `max_position_embeddings` values (e.g., Qwen3 `40,960` or Llama-3 `131,072`)
    /// never trigger unnecessary memory allocations.
    #[must_use]
    pub fn pack(&self, samples: &[TrainingSample]) -> Vec<TrainingSample> {
        let mut packed = Vec::new();
        let max_len = self.max_seq_len.max(1);

        for sample in samples {
            let n = sample
                .input_ids
                .len()
                .min(sample.target_ids.len())
                .min(sample.assistant_mask.len());
            if n == 0 {
                continue;
            }
            let k = sample.top_k;
            let has_valid_teacher = match (&sample.teacher_top_ids, &sample.teacher_top_logprobs) {
                (Some(ids), Some(lps)) if k > 0 => {
                    ids.len() >= n.saturating_mul(k) && lps.len() >= n.saturating_mul(k)
                }
                _ => false,
            };
            let mut offset = 0usize;
            while offset < n {
                let end = (offset + max_len).min(n);
                let inp = sample.input_ids[offset..end].to_vec();
                let tgt = sample.target_ids[offset..end].to_vec();
                let mask = sample.assistant_mask[offset..end].to_vec();
                if has_valid_teacher {
                    let t_ids = sample
                        .teacher_top_ids
                        .as_ref()
                        .map(|v| v[offset * k..end * k].to_vec());
                    let t_lps = sample
                        .teacher_top_logprobs
                        .as_ref()
                        .map(|v| v[offset * k..end * k].to_vec());
                    packed.push(TrainingSample {
                        input_ids: inp,
                        target_ids: tgt,
                        assistant_mask: mask,
                        teacher_top_ids: t_ids,
                        teacher_top_logprobs: t_lps,
                        top_k: k,
                        teacher_temperature: sample.teacher_temperature,
                        teacher_logit_standardized: sample.teacher_logit_standardized,
                    });
                } else {
                    packed.push(TrainingSample {
                        input_ids: inp,
                        target_ids: tgt,
                        assistant_mask: mask,
                        teacher_top_ids: None,
                        teacher_top_logprobs: None,
                        top_k: 0,
                        teacher_temperature: None,
                        teacher_logit_standardized: None,
                    });
                }
                offset = end;
            }
        }
        packed
    }
}

/// Configuration for [`DistillationTrainer`].
#[derive(Debug, Clone)]
pub struct TrainerConfig {
    /// Peak learning rate.
    pub learning_rate: f64,
    /// Minimum cosine-annealed learning rate.
    pub min_learning_rate: f64,
    /// Decoupled AdamW weight decay (applied only to 2D+ weight matrices, never norms/biases).
    pub weight_decay: f64,
    /// Gradient clipping L2 norm threshold.
    pub max_grad_norm: f64,
    /// Linear warmup steps.
    pub warmup_steps: usize,
    /// Total optimizer steps.
    pub total_steps: usize,
    /// Micro-batches accumulated per optimizer step.
    pub grad_accum_steps: usize,
    /// Hybrid distillation loss configuration.
    pub loss: HybridDistillationConfig,
    /// Optional softmax temperature annealing schedule overriding `loss.temperature`.
    pub temperature_schedule: Option<TemperatureSchedule>,
    /// Optional divergence annealing schedule overriding `loss.divergence`.
    pub divergence_schedule: Option<DivergenceSchedule>,
}

impl Default for TrainerConfig {
    fn default() -> Self {
        Self {
            learning_rate: 2e-4,
            min_learning_rate: 1e-5,
            weight_decay: 0.01,
            max_grad_norm: 1.0,
            warmup_steps: 5,
            total_steps: 100,
            grad_accum_steps: 1,
            loss: HybridDistillationConfig::default(),
            temperature_schedule: None,
            divergence_schedule: None,
        }
    }
}

/// Diagnostics returned after each optimizer step.
#[derive(Debug, Clone)]
pub struct StepMetrics {
    /// Current 1-based optimizer step index.
    pub step: usize,
    /// Mean hybrid loss across accumulated micro-batches.
    pub loss: f64,
    /// Global pre-clip L2 gradient norm.
    pub grad_norm: f64,
    /// Applied learning rate for this step.
    pub learning_rate: f64,
    /// Active softmax temperature used for KD loss on this step.
    pub temperature: f64,
}

/// Gradient-accumulating distillation trainer using `AdamW::step_external` with
/// norm/bias/LoRA/DoRA weight-decay exclusion and optional LoRA Anchor-KL regularization.
pub struct DistillationTrainer<
    T: coeus_ops::AttentionScalar + FloatElement + coeus_cpu::RealScalar + 'static,
    B: coeus_ops::BackendOps<T>
        + coeus_nn::SdpAttentionDispatch<T>
        + coeus_ops::AttentionOps<T>
        + coeus_ops::RotateHalfOps<T>
        + coeus_ops::RandomInitOps<T>
        + coeus_ops::OptimizerOps<T>
        + coeus_ops::CatOps<T>
        + coeus_ops::EmbeddingOps<T>
        + coeus_ops::BatchControlOps
        + Default
        + 'static,
> {
    /// Active optimizer owning moment buffers and shared gradient handles.
    ///
    /// Duplicate parameter tensor `Arc`s are released at construction so
    /// [`AdamW::step_external`] mutates `model` tensors in place with zero COW.
    pub optimizer: AdamW<T, B>,
    /// Maps each optimizer slot index to its canonical index in `model.trainable_vars_mut()`.
    opt_to_model: Vec<usize>,
    /// Warmup + cosine LR schedule.
    pub scheduler: WarmupCosine,
    /// Trainer hyperparameters.
    pub config: TrainerConfig,
    /// Completed optimizer steps.
    pub step_count: usize,
}

impl<
        T: coeus_ops::AttentionScalar + FloatElement + coeus_cpu::RealScalar + 'static,
        B: coeus_ops::BackendOps<T>
            + coeus_nn::SdpAttentionDispatch<T>
            + coeus_ops::AttentionOps<T>
            + coeus_ops::RotateHalfOps<T>
            + coeus_ops::RandomInitOps<T>
            + coeus_ops::OptimizerOps<T>
            + coeus_ops::CatOps<T>
            + coeus_ops::EmbeddingOps<T>
            + coeus_ops::BatchControlOps
            + Default
            + 'static,
    > DistillationTrainer<T, B>
{
    /// Build a trainer for `model`, placing 2D+ weights in the decayed group
    /// and 1D norm/bias parameters in the zero-weight-decay group.
    ///
    /// # Errors
    ///
    /// Returns an error string if optimizer allocation fails.
    pub fn new(model: &CausalLm<T, B>, config: TrainerConfig) -> Result<Self, String> {
        if let Some(ref sched) = config.temperature_schedule {
            sched.validate()?;
        }
        if let Some(ref sched) = config.divergence_schedule {
            sched.validate()?;
        }
        let all_params = model.trainable_named_parameters();
        let mut decay_params: Vec<(usize, Parameter<T, B>)> = Vec::new();
        let mut no_decay_params: Vec<(usize, Parameter<T, B>)> = Vec::new();

        for (model_idx, p) in all_params.into_iter().enumerate() {
            let is_no_decay = p.var.tensor.ndim() < 2
                || p.name.split('.').any(|seg| {
                    matches!(
                        seg,
                        "bias"
                            | "norm"
                            | "input_layernorm"
                            | "post_attention_layernorm"
                            | "q_norm"
                            | "k_norm"
                            | "embed_tokens"
                            | "lora_a"
                            | "lora_b"
                            | "lora_magnitude"
                    )
                });
            if is_no_decay {
                no_decay_params.push((model_idx, p));
            } else {
                decay_params.push((model_idx, p));
            }
        }

        let lr_t = <T as FloatElement>::from_f64(config.learning_rate);
        let wd_t = <T as FloatElement>::from_f64(config.weight_decay);
        let mut opt_to_model = Vec::with_capacity(decay_params.len() + no_decay_params.len());
        let mut groups = Vec::new();
        if !decay_params.is_empty() {
            let mut params = Vec::with_capacity(decay_params.len());
            for (idx, p) in decay_params {
                opt_to_model.push(idx);
                params.push(p);
            }
            groups.push(AdamWParamGroup {
                params,
                lr: lr_t,
                weight_decay: wd_t,
            });
        }
        if !no_decay_params.is_empty() {
            let mut params = Vec::with_capacity(no_decay_params.len());
            for (idx, p) in no_decay_params {
                opt_to_model.push(idx);
                params.push(p);
            }
            groups.push(AdamWParamGroup {
                params,
                lr: lr_t,
                weight_decay: T::ZERO,
            });
        }

        let mut optimizer = AdamW::from_groups(
            groups,
            <T as FloatElement>::from_f64(0.9),
            <T as FloatElement>::from_f64(0.95),
            <T as FloatElement>::from_f64(1e-8),
        )
        .map_err(|e| e.to_string())?;
        // Release duplicate tensor Arcs inside optimizer.params (keeping shared
        // grad buffers intact) so AdamW::step_external updates model tensors
        // strictly in place with zero copy-on-write cloning.
        let backend = B::default();
        let placeholder = Tensor::zeros_on([1], &backend).map_err(|e| e.to_string())?;
        for p in &mut optimizer.params {
            p.var.tensor = placeholder.clone();
        }
        let scheduler = WarmupCosine {
            warmup_steps: config.warmup_steps,
            t_max: config
                .total_steps
                .saturating_sub(config.warmup_steps)
                .max(1),
            eta_min: config.min_learning_rate,
        };

        Ok(Self {
            optimizer,
            opt_to_model,
            scheduler,
            config,
            step_count: 0,
        })
    }

    /// Execute one optimizer step over a batch of micro-batches, updating
    /// `model` parameters via `load_trainable_parameters`.
    ///
    /// # Errors
    ///
    /// Returns an error string on forward, loss, backward, clipping, or step failure.
    pub fn train_step(
        &mut self,
        model: &mut CausalLm<T, B>,
        micro_batches: &[TrainingSample],
    ) -> Result<StepMetrics, String> {
        if micro_batches.is_empty() {
            return Err("train_step requires at least one micro-batch".to_owned());
        }
        let valid_count = micro_batches
            .iter()
            .filter(|s| !s.input_ids.is_empty() && s.assistant_mask.iter().any(|&m| m))
            .count();
        if valid_count == 0 {
            return Err(
                "train_step has no non-empty micro-batches with active assistant tokens".to_owned(),
            );
        }
        // Use 1-based step index so step 1 starts with non-zero warmup LR.
        let next_step = self.step_count.saturating_add(1);
        let lr_f64 = self.scheduler.lr(self.config.learning_rate, next_step);
        let active_temp = self
            .config
            .temperature_schedule
            .map_or(self.config.loss.temperature, |sched| {
                sched.at(next_step, self.config.total_steps)
            });
        let active_div = self
            .config
            .divergence_schedule
            .map_or(self.config.loss.divergence, |sched| {
                sched.at(next_step, self.config.total_steps)
            });
        let step_loss_cfg = HybridDistillationConfig {
            temperature: active_temp,
            divergence: active_div,
            ..self.config.loss.clone()
        };
        self.optimizer.set_lr(<T as FloatElement>::from_f64(lr_f64));
        self.optimizer.zero_grad().map_err(|e| e.to_string())?;

        let backend = B::default();
        let inv_accum = 1.0 / <f64 as FloatElement>::from_count(valid_count);
        let max_pos = model.config.max_position_embeddings;
        let vocab_limit = model
            .config
            .vocab_size
            .min(model.embed_tokens.weight.tensor.shape()[0]);
        let embed_trainable = model.embed_tokens.weight.grad.is_some();
        let mut total_loss = 0.0_f64;

        for sample in micro_batches {
            if sample.input_ids.is_empty() || !sample.assistant_mask.iter().any(|&m| m) {
                continue;
            }
            if step_loss_cfg.kd_weight > 0.0 && sample.top_k > 0 {
                if let Some(rec_lskd) = sample.teacher_logit_standardized {
                    if rec_lskd != step_loss_cfg.logit_standardize {
                        return Err(format!(
                            "teacher cache logit_standardized ({rec_lskd}) does not match loss.logit_standardize ({})",
                            step_loss_cfg.logit_standardize
                        ));
                    }
                }
                if let Some(rec_temp) = sample.teacher_temperature {
                    if (rec_temp - active_temp).abs() > 1e-6 {
                        return Err(format!(
                            "teacher cache temperature ({rec_temp}) does not match active KD temperature ({active_temp})"
                        ));
                    }
                }
            }
            if sample.input_ids.len() > max_pos {
                return Err(format!(
                    "sample length {} exceeds max_position_embeddings {max_pos}",
                    sample.input_ids.len()
                ));
            }
            let ids_u32: Vec<u32> = sample
                .input_ids
                .iter()
                .map(|&id| {
                    if id >= vocab_limit {
                        return Err(format!("token id {id} exceeds vocab limit {vocab_limit}"));
                    }
                    u32::try_from(id).map_err(|_| format!("token id {id} overflows u32"))
                })
                .collect::<Result<_, _>>()?;
            let input_tensor = Tensor::from_slice_on([1, ids_u32.len()], &ids_u32, &backend)
                .map_err(|e| e.to_string())?;

            let mut inner_err: Option<String> = None;
            let batch_res = backend.with_batch(|_| {
                let res = (|| -> Result<f64, String> {
                    // Optional Anchor-KL reference hidden state (free with LoRA disabled).
                    // Use an RAII guard so adapters are ALWAYS re-enabled on error OR panic.
                    let anchor_hidden =
                        if self.config.loss.anchor_kl_weight > 0.0 && model.lora_active {
                            struct AdapterRestoreGuard<'m, T2, B2>
                            where
                                T2: coeus_ops::AttentionScalar
                                    + FloatElement
                                    + coeus_cpu::RealScalar
                                    + 'static,
                                B2: coeus_ops::BackendOps<T2>
                                    + coeus_nn::SdpAttentionDispatch<T2>
                                    + coeus_ops::AttentionOps<T2>
                                    + coeus_ops::RotateHalfOps<T2>
                                    + coeus_ops::RandomInitOps<T2>
                                    + coeus_ops::CatOps<T2>
                                    + coeus_ops::EmbeddingOps<T2>
                                    + Default
                                    + 'static,
                            {
                                model: &'m mut CausalLm<T2, B2>,
                            }
                            impl<T2, B2> Drop for AdapterRestoreGuard<'_, T2, B2>
                            where
                                T2: coeus_ops::AttentionScalar
                                    + FloatElement
                                    + coeus_cpu::RealScalar
                                    + 'static,
                                B2: coeus_ops::BackendOps<T2>
                                    + coeus_nn::SdpAttentionDispatch<T2>
                                    + coeus_ops::AttentionOps<T2>
                                    + coeus_ops::RotateHalfOps<T2>
                                    + coeus_ops::RandomInitOps<T2>
                                    + coeus_ops::CatOps<T2>
                                    + coeus_ops::EmbeddingOps<T2>
                                    + Default
                                    + 'static,
                            {
                                fn drop(&mut self) {
                                    self.model.set_adapters_enabled(true);
                                }
                            }
                            model.set_adapters_enabled(false);
                            let adapter_guard = AdapterRestoreGuard { model };
                            let _no_grad = no_grad_guard();
                            let ref_h = adapter_guard
                                .model
                                .forward_hidden_u32_unchecked(&input_tensor, 0, None)
                                .map_err(|e| e.to_string())?
                                .tensor;
                            drop(adapter_guard);
                            Some(ref_h)
                        } else {
                            None
                        };

                    // RAII guard ensures `end_dora_cache()` executes on early return or panic.
                    struct DoraStepGuard<'m, T2, B2>
                    where
                        T2: coeus_ops::AttentionScalar
                            + FloatElement
                            + coeus_cpu::RealScalar
                            + 'static,
                        B2: coeus_ops::BackendOps<T2>
                            + coeus_nn::SdpAttentionDispatch<T2>
                            + coeus_ops::AttentionOps<T2>
                            + coeus_ops::RotateHalfOps<T2>
                            + coeus_ops::RandomInitOps<T2>
                            + coeus_ops::CatOps<T2>
                            + coeus_ops::EmbeddingOps<T2>
                            + Default
                            + 'static,
                    {
                        model: &'m CausalLm<T2, B2>,
                    }
                    impl<T2, B2> Drop for DoraStepGuard<'_, T2, B2>
                    where
                        T2: coeus_ops::AttentionScalar
                            + FloatElement
                            + coeus_cpu::RealScalar
                            + 'static,
                        B2: coeus_ops::BackendOps<T2>
                            + coeus_nn::SdpAttentionDispatch<T2>
                            + coeus_ops::AttentionOps<T2>
                            + coeus_ops::RotateHalfOps<T2>
                            + coeus_ops::RandomInitOps<T2>
                            + coeus_ops::CatOps<T2>
                            + coeus_ops::EmbeddingOps<T2>
                            + Default
                            + 'static,
                    {
                        fn drop(&mut self) {
                            self.model.end_dora_cache();
                        }
                    }
                    model.begin_dora_cache();
                    let _dora_guard = DoraStepGuard { model };

                    let hidden = if embed_trainable {
                        model
                            .forward_hidden_u32(&input_tensor, 0, None)
                            .map_err(|e| e.to_string())?
                    } else {
                        model
                            .forward_hidden_u32_unchecked(&input_tensor, 0, None)
                            .map_err(|e| e.to_string())?
                    };

                    let teacher_lps_t: Option<Vec<T>> =
                        sample.teacher_top_logprobs.as_ref().map(|lps| {
                            lps.iter()
                                .map(|&x| <T as FloatElement>::from_f64(f64::from(x)))
                                .collect()
                        });
                    let teacher_arg = match (&sample.teacher_top_ids, &teacher_lps_t) {
                        (Some(ids), Some(lps)) if sample.top_k > 0 => {
                            Some((ids.as_slice(), lps.as_slice(), sample.top_k))
                        }
                        _ => None,
                    };

                    // `inv_accum` scales BOTH `lm_head` (including tied `embed_tokens`) AND `hidden_grad`.
                    let (sample_loss, hidden_grad) = chunked_lm_head_distill_loss_and_grad(
                        model,
                        &hidden,
                        &sample.target_ids,
                        &sample.assistant_mask,
                        teacher_arg,
                        anchor_hidden.as_ref(),
                        &step_loss_cfg,
                        inv_accum,
                    )?;

                    hidden
                        .backward_with_seed(hidden_grad)
                        .map_err(|e| e.to_string())?;
                    Ok(sample_loss)
                })();
                match res {
                    Ok(v) => Ok(Some(v)),
                    Err(e) => {
                        inner_err = Some(e);
                        Ok(None)
                    }
                }
            });
            let sample_loss = match (inner_err, batch_res) {
                (Some(err), Ok(_)) => return Err(err),
                (Some(err), Err(flush_err)) => {
                    return Err(format!("{err} (batch flush also failed: {flush_err})"))
                }
                (None, Err(flush_err)) => return Err(flush_err.to_string()),
                (None, Ok(Some(v))) => v,
                (None, Ok(None)) => {
                    return Err("deferred batch exited without result or error".to_owned())
                }
            };
            total_loss += sample_loss * inv_accum;
        }

        let max_norm_t = <T as FloatElement>::from_f64(self.config.max_grad_norm);
        let grad_norm_t = self
            .optimizer
            .clip_grad_norm(max_norm_t)
            .map_err(|e| e.to_string())?;
        let grad_norm = <T as coeus_core::NumericElement>::to_f64(grad_norm_t);

        // Zero-COW in-place parameter update via AdamW::step_external in optimizer slot order.
        let mut model_slots: Vec<Option<&mut coeus_autograd::Var<T, B>>> =
            model.trainable_vars_mut().into_iter().map(Some).collect();
        if model_slots.len() != self.opt_to_model.len() {
            return Err(format!(
                "trainable parameter count mismatch: model={}, optimizer={}",
                model_slots.len(),
                self.opt_to_model.len()
            ));
        }
        let mut live_vars = Vec::with_capacity(self.opt_to_model.len());
        for &model_idx in &self.opt_to_model {
            let slot = model_slots
                .get_mut(model_idx)
                .ok_or_else(|| format!("model parameter index {model_idx} out of bounds"))?;
            let var = slot
                .take()
                .ok_or_else(|| format!("duplicate model parameter index {model_idx}"))?;
            live_vars.push(var);
        }
        self.optimizer
            .step_external(&mut live_vars)
            .map_err(|e| e.to_string())?;
        drop(live_vars);
        model.clear_dora_cache();

        self.step_count += 1;
        Ok(StepMetrics {
            step: self.step_count,
            loss: total_loss,
            grad_norm,
            learning_rate: lr_f64,
            temperature: active_temp,
        })
    }
}
