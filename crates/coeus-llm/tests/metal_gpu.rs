//! Live Apple Silicon Metal GPU integration tests for `coeus-llm`.
#![cfg(all(feature = "metal", target_os = "macos"))]
#![expect(
    clippy::unwrap_used,
    reason = "integration test assertions surface failures immediately"
)]

use coeus_autograd::DivergenceKind;
use coeus_core::{MoiraiBackend, NumericElement};
use coeus_llm::distill::{
    extract_teacher_topk_logits, DistillationTrainer, HybridDistillationConfig, TrainerConfig,
    TrainingSample,
};
use coeus_llm::{
    generate, generate_with_metrics, ByteTokenizer, CausalLm, CausalLmConfig, ChatRole,
    ChatTemplate, ChatTurn, GenerationConfig, Tokenizer,
};
use coeus_metal::{metal_device_limits, metal_supports_f16, MetalBackend};
use coeus_nn::LoraConfig;
use coeus_tensor::Tensor;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

struct TempFileGuard(PathBuf);

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn create(tag: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "coeus_llm_metal_{tag}_{}_{nanos}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).unwrap();
        Self(path)
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn tiny_config(vocab_size: usize, tie_word_embeddings: bool) -> CausalLmConfig {
    let mut cfg = CausalLmConfig::tiny_scratch(vocab_size);
    cfg.hidden_size = 32;
    cfg.intermediate_size = 64;
    cfg.num_hidden_layers = 2;
    cfg.num_attention_heads = 4;
    cfg.num_key_value_heads = 2;
    cfg.head_dim = 8;
    cfg.max_position_embeddings = 128;
    cfg.tie_word_embeddings = tie_word_embeddings;
    cfg.bos_token_id = Some(0);
    cfg.eos_token_id = Some(vocab_size - 1);
    cfg.eos_token_ids = vec![vocab_size - 1];
    cfg.pad_token_id = Some(0);
    cfg
}

fn sample_path(tag: &str) -> TempFileGuard {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    TempFileGuard(std::env::temp_dir().join(format!(
        "coeus_llm_metal_{tag}_{}_{nanos}.safetensors",
        std::process::id()
    )))
}

#[test]
fn metal_device_reports_apple_silicon_capabilities() {
    let limits = metal_device_limits().unwrap();
    assert!(
        limits.max_buffer_size >= 256_u64 << 20,
        "expected >= 256 MiB max_buffer_size, got {}",
        limits.max_buffer_size
    );
    assert!(
        limits.max_storage_buffer_binding_size.unwrap_or(0) >= 256_u64 << 20,
        "expected >= 256 MiB max_storage_buffer_binding_size, got {:?}",
        limits.max_storage_buffer_binding_size
    );
    let _has_f16 = metal_supports_f16().unwrap();
}

#[test]
fn metal_causal_lm_forward_and_kv_cache_generation_match_cpu() {
    let cfg = tiny_config(64, false);
    let cpu_model = CausalLm::<f32, MoiraiBackend>::new(cfg.clone(), 42).unwrap();
    let weights_file = sample_path("parity");
    cpu_model
        .save_trainable_safetensors(&weights_file.0)
        .unwrap();

    let mut metal_model = CausalLm::<f32, MetalBackend>::new(cfg, 999).unwrap();
    metal_model
        .load_trainable_safetensors(&weights_file.0)
        .unwrap();

    let prompt_ids: Vec<usize> = vec![1, 5, 12, 7, 3, 21];
    let prompt_u32: Vec<u32> = prompt_ids
        .iter()
        .map(|&id| u32::try_from(id).unwrap())
        .collect();

    let cpu_backend = MoiraiBackend::new();
    let metal_backend = MetalBackend::default();

    let inp_cpu = Tensor::from_slice_on([1, prompt_u32.len()], &prompt_u32, &cpu_backend).unwrap();
    let inp_gpu =
        Tensor::from_slice_on([1, prompt_u32.len()], &prompt_u32, &metal_backend).unwrap();

    let logits_cpu = cpu_model.forward_logits_u32(&inp_cpu, 0, None).unwrap();
    let logits_gpu = metal_model.forward_logits_u32(&inp_gpu, 0, None).unwrap();

    assert_eq!(logits_cpu.tensor.shape(), logits_gpu.tensor.shape());
    let host_cpu = logits_cpu.tensor.as_slice();
    let host_gpu = logits_gpu.tensor.to_vec().unwrap();

    let mut max_diff = 0.0_f32;
    for (&a, &b) in host_cpu.iter().zip(host_gpu.iter()) {
        assert!(b.is_finite(), "non-finite Metal logit: {b}");
        let diff = (a - b).abs();
        if diff > max_diff {
            max_diff = diff;
        }
    }
    assert!(
        max_diff < 1e-3,
        "CPU vs Metal forward_logits_u32 max abs diff {max_diff} >= 1e-3"
    );

    let gen_cfg = GenerationConfig {
        max_new_tokens: 6,
        temperature: 0.0,
        repetition_penalty: 1.0,
        ..GenerationConfig::default()
    };
    let out_cpu = generate(&cpu_model, &prompt_ids, &gen_cfg).unwrap();
    let out_gpu = generate(&metal_model, &prompt_ids, &gen_cfg).unwrap();
    assert_eq!(
        out_cpu, out_gpu,
        "greedy KV-cached generation diverged: cpu={out_cpu:?} gpu={out_gpu:?}"
    );
}

#[test]
fn metal_lora_distillation_with_anchor_kl_converges() {
    let tok = ByteTokenizer;
    let cfg = tiny_config(tok.vocab_size(), true);
    let teacher = CausalLm::<f32, MetalBackend>::new(cfg.clone(), 101).unwrap();
    let mut student = CausalLm::<f32, MetalBackend>::new(cfg, 202).unwrap();
    student
        .inject_lora(
            &LoraConfig {
                rank: 4,
                alpha: 8.0,
                dropout: 0.0,
                ..LoraConfig::default()
            },
            303,
        )
        .unwrap();

    let turns = vec![
        ChatTurn {
            role: ChatRole::User,
            content: "What governs acoustic wave speed in soft tissue?".to_owned(),
            reasoning: None,
        },
        ChatTurn {
            role: ChatRole::Assistant,
            content: "c = sqrt(1 / (rho * kappa)) ~ 1540 m/s.".to_owned(),
            reasoning: None,
        },
    ];
    let enc = ChatTemplate::Plain.encode_conversation(&turns, &tok);
    let (top_ids, top_lps) = extract_teacher_topk_logits(&teacher, &enc.input_ids, 8, 2.0).unwrap();
    let sample = TrainingSample {
        input_ids: enc.input_ids,
        target_ids: enc.target_ids,
        assistant_mask: enc.assistant_mask,
        teacher_top_ids: Some(top_ids),
        teacher_top_logprobs: Some(top_lps),
        top_k: 8,
        teacher_temperature: Some(2.0),
        teacher_logit_standardized: Some(false),
    };

    let mut trainer = DistillationTrainer::new(
        &student,
        TrainerConfig {
            learning_rate: 5e-3,
            min_learning_rate: 5e-4,
            warmup_steps: 2,
            total_steps: 10,
            loss: HybridDistillationConfig {
                ce_weight: 0.4,
                kd_weight: 0.6,
                anchor_kl_weight: 0.05,
                temperature: 2.0,
                divergence: DivergenceKind::ForwardKl,
                chunk_tokens: 16,
                ..HybridDistillationConfig::default()
            },
            ..TrainerConfig::default()
        },
    )
    .unwrap();

    let mut losses = Vec::new();
    for _ in 0..8 {
        let m = trainer
            .train_step(&mut student, std::slice::from_ref(&sample))
            .unwrap();
        assert!(
            m.loss.is_finite(),
            "non-finite Metal loss at step {}",
            m.step
        );
        assert!(
            m.grad_norm.is_finite(),
            "non-finite Metal grad_norm at step {}",
            m.step
        );
        losses.push(m.loss);
    }

    assert!(
        losses.last().unwrap() < losses.first().unwrap(),
        "expected Metal LoRA distillation loss to decrease: {losses:?}"
    );
}

#[test]
fn metal_full_finetune_backward_exercises_gpu_embedding_scatter_add() {
    let cfg = tiny_config(32, false);
    let mut cpu_model = CausalLm::<f32, MoiraiBackend>::new(cfg.clone(), 77).unwrap();
    let weights_file = sample_path("full_ft");
    cpu_model
        .save_trainable_safetensors(&weights_file.0)
        .unwrap();

    let mut metal_model = CausalLm::<f32, MetalBackend>::new(cfg, 88).unwrap();
    metal_model
        .load_trainable_safetensors(&weights_file.0)
        .unwrap();
    let before = metal_model.embed_tokens.weight.tensor.to_vec().unwrap();

    let sample = TrainingSample {
        input_ids: vec![1, 2, 3, 2, 4, 1],
        target_ids: vec![2, 3, 2, 4, 1, 5],
        assistant_mask: vec![false, true, true, true, true, true],
        teacher_top_ids: None,
        teacher_top_logprobs: None,
        top_k: 0,
        teacher_temperature: None,
        teacher_logit_standardized: None,
    };

    let make_trainer_cfg = || TrainerConfig {
        learning_rate: 1e-2,
        min_learning_rate: 1e-2,
        warmup_steps: 1,
        total_steps: 2,
        weight_decay: 0.0,
        loss: HybridDistillationConfig {
            ce_weight: 1.0,
            kd_weight: 0.0,
            anchor_kl_weight: 0.0,
            chunk_tokens: 3,
            ..HybridDistillationConfig::default()
        },
        ..TrainerConfig::default()
    };

    let mut cpu_trainer = DistillationTrainer::new(&cpu_model, make_trainer_cfg()).unwrap();
    let mut metal_trainer = DistillationTrainer::new(&metal_model, make_trainer_cfg()).unwrap();

    for _ in 0..2 {
        let mc = cpu_trainer
            .train_step(&mut cpu_model, std::slice::from_ref(&sample))
            .unwrap();
        let mm = metal_trainer
            .train_step(&mut metal_model, std::slice::from_ref(&sample))
            .unwrap();
        assert!(mm.loss.is_finite());
        assert!(mm.grad_norm.is_finite() && mm.grad_norm > 0.0);
        assert!(
            (mc.loss - mm.loss).abs() < 1e-3,
            "full-finetune CPU vs Metal loss mismatch: cpu={} metal={}",
            mc.loss,
            mm.loss
        );
    }

    let after_cpu = cpu_model.embed_tokens.weight.tensor.as_slice();
    let after_metal = metal_model.embed_tokens.weight.tensor.to_vec().unwrap();
    assert!(after_metal.iter().all(|v| v.is_finite()));

    let d = 32usize;
    let touched = [1usize, 2, 3, 4];
    for row in 0..32usize {
        let s = row * d;
        let row_max_delta = before[s..s + d]
            .iter()
            .zip(after_metal[s..s + d].iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        if touched.contains(&row) {
            assert!(
                row_max_delta > 1e-6,
                "expected referenced embedding row {row} to update, got max_delta={row_max_delta}"
            );
        } else {
            assert_eq!(
                row_max_delta, 0.0,
                "expected unreferenced embedding row {row} to stay unchanged, got {row_max_delta}"
            );
        }
    }

    let max_emb_diff = after_cpu
        .iter()
        .zip(after_metal.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_emb_diff < 1e-3,
        "GPU embedding_backward_on_device diverged from CPU: max_diff={max_emb_diff}"
    );
}

#[test]
fn metal_out_of_range_token_id_returns_error() {
    let cfg = tiny_config(32, false);
    let model = CausalLm::<f32, MetalBackend>::new(cfg, 55).unwrap();
    let metal = MetalBackend::default();
    let bad = Tensor::from_slice_on([1, 2], &[1u32, 32], &metal).unwrap();
    let res = model.forward_logits_u32(&bad, 0, None);
    assert!(
        res.is_err(),
        "expected error for out-of-range u32 token ID on Metal"
    );
}

#[test]
fn metal_chunked_prefill_and_gradient_checkpointing_match_cpu() {
    let mut cfg = tiny_config(64, true);
    cfg.gradient_checkpointing = true;
    let cpu_model = CausalLm::<f32, MoiraiBackend>::new(cfg.clone(), 123).unwrap();
    let weights_file = sample_path("chunked_ckpt");
    cpu_model
        .save_trainable_safetensors(&weights_file.0)
        .unwrap();

    let mut metal_model = CausalLm::<f32, MetalBackend>::new(cfg, 456).unwrap();
    metal_model
        .load_trainable_safetensors(&weights_file.0)
        .unwrap();

    let cpu = MoiraiBackend::new();
    let metal = MetalBackend::default();

    // Multi-token chunked prefill (position_offset > 0).
    let mut cpu_caches = cpu_model.new_kv_caches();
    let mut metal_caches = metal_model.new_kv_caches();
    let c1: Vec<u32> = vec![1, 4, 9];
    let c2: Vec<u32> = vec![2, 7, 5];

    let c1_cpu = Tensor::from_slice_on([1, 3], &c1, &cpu).unwrap();
    let c1_gpu = Tensor::from_slice_on([1, 3], &c1, &metal).unwrap();
    let _ = cpu_model
        .forward_logits_u32(&c1_cpu, 0, Some(&mut cpu_caches))
        .unwrap();
    let _ = metal_model
        .forward_logits_u32(&c1_gpu, 0, Some(&mut metal_caches))
        .unwrap();

    let c2_cpu = Tensor::from_slice_on([1, 3], &c2, &cpu).unwrap();
    let c2_gpu = Tensor::from_slice_on([1, 3], &c2, &metal).unwrap();
    let out_cpu = cpu_model
        .forward_logits_u32(&c2_cpu, 3, Some(&mut cpu_caches))
        .unwrap();
    let out_gpu = metal_model
        .forward_logits_u32(&c2_gpu, 3, Some(&mut metal_caches))
        .unwrap();

    let max_diff = out_cpu
        .tensor
        .as_slice()
        .iter()
        .zip(out_gpu.tensor.to_vec().unwrap().iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_diff < 1e-3,
        "chunked prefill (position_offset=3) CPU vs Metal max_diff={max_diff}"
    );

    // Gradient checkpointing training step on Metal.
    let sample = TrainingSample {
        input_ids: vec![1, 4, 9, 2, 7, 5],
        target_ids: vec![4, 9, 2, 7, 5, 8],
        assistant_mask: vec![false, true, true, true, true, true],
        teacher_top_ids: None,
        teacher_top_logprobs: None,
        top_k: 0,
        teacher_temperature: None,
        teacher_logit_standardized: None,
    };
    let mut trainer = DistillationTrainer::new(
        &metal_model,
        TrainerConfig {
            learning_rate: 1e-3,
            min_learning_rate: 1e-3,
            warmup_steps: 1,
            total_steps: 1,
            loss: HybridDistillationConfig {
                ce_weight: 1.0,
                kd_weight: 0.0,
                anchor_kl_weight: 0.0,
                chunk_tokens: 3,
                ..HybridDistillationConfig::default()
            },
            ..TrainerConfig::default()
        },
    )
    .unwrap();
    let m = trainer
        .train_step(&mut metal_model, std::slice::from_ref(&sample))
        .unwrap();
    assert!(m.loss.is_finite());
    assert!(m.grad_norm.is_finite() && m.grad_norm > 0.0);
}

#[test]
fn metal_clip_grad_norm_large_magnitude_does_not_overflow() {
    use coeus_autograd::Var;
    use coeus_optim::clip_grad_norm;

    let metal = MetalBackend::default();
    let p = Var::new(
        Tensor::from_slice_on([4], &[1.0_f32; 4], &metal).unwrap(),
        true,
    )
    .unwrap();
    // 1e25 squared overflows f32 (> 3.4e38) without max-abs scaling.
    let big_grad = Tensor::from_slice_on([4], &[3.0e25_f32, 4.0e25_f32, 0.0, 0.0], &metal).unwrap();
    p.set_grad(big_grad);

    let norm = clip_grad_norm(std::slice::from_ref(&p), 1.0_f32).unwrap();
    assert!(
        norm.is_finite(),
        "expected finite norm for 1e25 grad, got {norm}"
    );
    let rel_err = (norm - 5.0e25_f32).abs() / 5.0e25_f32;
    assert!(rel_err < 1e-4, "expected norm ~5e25, got {norm}");

    let clipped = p.grad().unwrap().to_vec().unwrap();
    assert!((clipped[0] - 0.6).abs() < 1e-4, "clipped[0]={}", clipped[0]);
    assert!((clipped[1] - 0.8).abs() < 1e-4, "clipped[1]={}", clipped[1]);
    assert_eq!(clipped[2], 0.0);
    assert_eq!(clipped[3], 0.0);

    // Verify NaN propagation on Metal overcomes Hephaestus MaxOp finite identity.
    for case in [
        [f32::NAN, f32::NAN, f32::NAN, f32::NAN],
        [f32::NAN, 0.0, 0.0, 0.0],
        [f32::NAN, f32::INFINITY, 0.0, 0.0],
    ] {
        let g = Tensor::from_slice_on([4], &case, &metal).unwrap();
        p.set_grad(g);
        let n = clip_grad_norm(std::slice::from_ref(&p), 1.0_f32).unwrap();
        assert!(n.is_nan(), "expected NaN norm for {case:?}, got {n}");
    }
}

#[test]
fn metal_continual_distillation_pipeline_promotes_and_resumes() {
    use coeus_llm::continual::{
        verify_conversation_record, ConversationRecord, DomainTag, PromotionDecision, PromotionGate,
    };
    use coeus_llm::pipeline::{
        run_continual_distillation_cycle, split_train_and_benchmark, AdapterManifest,
        ContinualRunConfig,
    };

    let dir_guard = TempDirGuard::create("pipeline");
    let dir = &dir_guard.0;

    let make_rec = |id: &str, domain: DomainTag, u: &str, a: &str| {
        let mut rec = ConversationRecord {
            conversation_id: id.to_owned(),
            source_model: "metal_test".to_owned(),
            timestamp: None,
            domain_tags: vec![domain],
            turns: vec![
                ChatTurn {
                    role: ChatRole::User,
                    content: u.to_owned(),
                    reasoning: None,
                },
                ChatTurn {
                    role: ChatRole::Assistant,
                    content: a.to_owned(),
                    reasoning: None,
                },
            ],
            quality_score: 1.0,
            verification: coeus_llm::continual::VerificationStatus::Unverified,
        };
        verify_conversation_record(&mut rec, domain == DomainTag::Rust);
        rec
    };

    let records = vec![
        make_rec(
            "u1",
            DomainTag::Ultrasound,
            "Acoustic impedance?",
            "Z = rho * c.",
        ),
        make_rec(
            "u2",
            DomainTag::Ultrasound,
            "Acoustic impedance?",
            "Z = rho * c.",
        ),
        make_rec(
            "r1",
            DomainTag::Rust,
            "Add fn?",
            "```rust\npub fn add(a: i32, b: i32) -> i32 { a + b }\n```",
        ),
        make_rec(
            "r2",
            DomainTag::Rust,
            "Add fn?",
            "```rust\npub fn add(a: i32, b: i32) -> i32 { a + b }\n```",
        ),
    ];
    let split = split_train_and_benchmark(&records, 1);
    assert_eq!(split.train.len(), 2);
    assert_eq!(split.benchmark.domain_sets.len(), 2);

    let tok = ByteTokenizer;
    let cfg = tiny_config(tok.vocab_size(), true);
    let mut model = CausalLm::<f32, MetalBackend>::new(cfg.clone(), 404).unwrap();

    let run1_cfg = ContinualRunConfig {
        output_dir: dir.clone(),
        template: ChatTemplate::Plain,
        lora: Some(LoraConfig {
            rank: 4,
            alpha: 8.0,
            dropout: 0.0,
            ..LoraConfig::default()
        }),
        trainer: TrainerConfig {
            learning_rate: 5e-3,
            min_learning_rate: 5e-3,
            warmup_steps: 1,
            total_steps: 4,
            loss: HybridDistillationConfig {
                ce_weight: 1.0,
                kd_weight: 0.0,
                anchor_kl_weight: 0.02,
                chunk_tokens: 32,
                ..HybridDistillationConfig::default()
            },
            ..TrainerConfig::default()
        },
        gate: PromotionGate {
            max_anchor_nll_regression: 0.5,
            min_mean_improvement: 0.0,
        },
        steps: 2,
        samples_per_step: 2,
        max_seq_len: 128,
        seed: 19,
        resume_adapter: None,
        resume_optimizer: None,
    };

    let out1 = run_continual_distillation_cycle(
        &mut model,
        &split.train,
        &split.benchmark,
        None,
        &tok,
        "scratch-metal",
        &run1_cfg,
    )
    .unwrap();
    assert!(matches!(out1.decision, PromotionDecision::Promote { .. }));
    let m1 = AdapterManifest::load(&out1.manifest_path).unwrap();
    assert_eq!(m1.version, 1);
    assert_eq!(m1.step, 2);

    // Second resumed cycle on Metal verifying promoted/ optimizer + step continuity.
    let mut run2_cfg = run1_cfg;
    run2_cfg.resume_adapter = out1.promoted_adapter_path.clone();
    run2_cfg.resume_optimizer = Some(dir.join("promoted/optimizer.safetensors"));
    run2_cfg.steps = 2;
    let out2 = run_continual_distillation_cycle(
        &mut model,
        &split.train,
        &split.benchmark,
        None,
        &tok,
        "scratch-metal",
        &run2_cfg,
    )
    .unwrap();
    assert!(matches!(out2.decision, PromotionDecision::Promote { .. }));
    let m2 = AdapterManifest::load(&out2.manifest_path).unwrap();
    assert_eq!(m2.version, 2);
    assert_eq!(m2.step, 4);

    // Fresh Metal base model auto-injects LoRA via `load_adapter_safetensors` and matches logits.
    let mut fresh = CausalLm::<f32, MetalBackend>::new(cfg, 404).unwrap();
    fresh
        .load_adapter_safetensors(out2.promoted_adapter_path.as_ref().unwrap())
        .unwrap();
    assert!(fresh.lora_active);
    let metal = MetalBackend::default();
    let inp = Tensor::from_slice_on([1, 4], &[1u32, 2, 3, 4], &metal).unwrap();
    let lg1 = model.forward_logits_u32(&inp, 0, None).unwrap();
    let lg2 = fresh.forward_logits_u32(&inp, 0, None).unwrap();
    for (a, b) in lg1
        .tensor
        .to_vec()
        .unwrap()
        .iter()
        .zip(lg2.tensor.to_vec().unwrap().iter())
    {
        assert!(
            (a - b).abs() < 1e-5,
            "Metal fresh adapter reload mismatch: {a} vs {b}"
        );
    }
}

fn assert_slice_close_f32(actual: &[f32], expected: &[f32], tol: f32, label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
    for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        assert!(a.is_finite(), "{label}[{i}]: non-finite Metal value {a}");
        assert!(
            (a - e).abs() <= tol,
            "{label}[{i}]: metal={a}, cpu={e}, diff={}, tol={tol}",
            (a - e).abs()
        );
    }
}

#[test]
fn metal_distill_losses_match_cpu_forward_and_backward() {
    use coeus_autograd::{
        distillation_kl_loss_dense, distillation_kl_loss_sparse_topk, masked_cross_entropy_loss,
        Var,
    };

    let cpu = MoiraiBackend::new();
    let metal = MetalBackend::default();

    // 1. Masked cross-entropy (partial mask + non-unit upstream seed).
    let logits_data = [
        0.5_f32, -0.3, 1.2, 0.1, -0.7, // active, target=2
        2.0, -1.0, 0.4, 0.7, 0.2, // masked
        -0.8, 0.9, 0.2, -0.1, 1.3, // active, target=4
        0.1, 0.2, 0.3, 0.4, 0.5, // masked
    ];
    let targets = [2usize, usize::MAX, 4, usize::MAX];
    let x_cpu = Var::new(
        Tensor::from_slice_on([4, 5], &logits_data, &cpu).unwrap(),
        true,
    )
    .unwrap();
    let x_gpu = Var::new(
        Tensor::from_slice_on([4, 5], &logits_data, &metal).unwrap(),
        true,
    )
    .unwrap();
    let l_cpu = masked_cross_entropy_loss(&x_cpu, &targets, usize::MAX).unwrap();
    let l_gpu = masked_cross_entropy_loss(&x_gpu, &targets, usize::MAX).unwrap();
    l_cpu
        .backward_with_seed(Tensor::from_slice_on([1], &[2.25_f32], &cpu).unwrap())
        .unwrap();
    l_gpu
        .backward_with_seed(Tensor::from_slice_on([1], &[2.25_f32], &metal).unwrap())
        .unwrap();
    assert_slice_close_f32(
        &l_gpu.tensor.to_vec().unwrap(),
        l_cpu.tensor.as_slice(),
        1e-4,
        "metal_ce_loss",
    );
    assert_slice_close_f32(
        &x_gpu.grad().unwrap().to_vec().unwrap(),
        x_cpu.grad().unwrap().as_slice(),
        1e-4,
        "metal_ce_grad",
    );
    assert_eq!(&x_gpu.grad().unwrap().to_vec().unwrap()[5..10], &[0.0; 5]);

    // 2. Dense KL across all 3 divergences + partial -inf + masked all -inf teacher row.
    let s_data = [
        0.2_f32, -0.5, 1.1, 0.3, // active, finite teacher
        -0.7, 0.4, 0.9, -0.2, // masked, all -inf teacher
        1.5, -2.0, 0.1, 0.7, // active, partial -inf teacher
    ];
    let t_data = [
        0.8_f32,
        -0.1,
        0.2,
        -0.4, // finite
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
        f32::NEG_INFINITY, // masked
        0.3,
        f32::NEG_INFINITY,
        -0.5,
        0.6, // partial -inf
    ];
    let mask = [true, false, true];
    let t_cpu = Tensor::from_slice_on([3, 4], &t_data, &cpu).unwrap();
    let t_gpu = Tensor::from_slice_on([3, 4], &t_data, &metal).unwrap();

    for div in [
        DivergenceKind::ForwardKl,
        DivergenceKind::ReverseKl,
        DivergenceKind::GeneralizedJsd { beta: 0.35 },
    ] {
        let s_cpu = Var::new(Tensor::from_slice_on([3, 4], &s_data, &cpu).unwrap(), true).unwrap();
        let s_gpu = Var::new(
            Tensor::from_slice_on([3, 4], &s_data, &metal).unwrap(),
            true,
        )
        .unwrap();
        let lc = distillation_kl_loss_dense(&s_cpu, &t_cpu, 2.0, div, Some(&mask)).unwrap();
        let lg = distillation_kl_loss_dense(&s_gpu, &t_gpu, 2.0, div, Some(&mask)).unwrap();
        lc.backward().unwrap();
        lg.backward().unwrap();
        let label = format!("metal_dense_{div:?}");
        assert_slice_close_f32(
            &lg.tensor.to_vec().unwrap(),
            lc.tensor.as_slice(),
            1e-4,
            &label,
        );
        assert_slice_close_f32(
            &s_gpu.grad().unwrap().to_vec().unwrap(),
            s_cpu.grad().unwrap().as_slice(),
            1e-4,
            &label,
        );
        assert_eq!(&s_gpu.grad().unwrap().to_vec().unwrap()[4..8], &[0.0; 4]);
    }

    // 3. Sparse top-K KL across all 3 divergences + duplicate IDs + -inf lp.
    let sp_data = [
        0.3_f32, -0.2, 0.9, 0.1, -0.5, // active, dup id 2
        -0.4, 0.7, 0.2, -0.8, 0.5, // masked
        0.6, -0.1, 0.4, -0.3, 0.8, // active, -inf lp
    ];
    let sp_ids = [2u32, 2, 0, 1, 3, 4, 4, 1, 2];
    let sp_lps = [
        0.30_f32.ln(),
        0.25_f32.ln(),
        0.20_f32.ln(),
        0.40_f32.ln(),
        0.30_f32.ln(),
        0.10_f32.ln(),
        0.50_f32.ln(),
        f32::NEG_INFINITY,
        0.25_f32.ln(),
    ];
    for div in [
        DivergenceKind::ForwardKl,
        DivergenceKind::ReverseKl,
        DivergenceKind::GeneralizedJsd { beta: 0.4 },
    ] {
        let s_cpu = Var::new(Tensor::from_slice_on([3, 5], &sp_data, &cpu).unwrap(), true).unwrap();
        let s_gpu = Var::new(
            Tensor::from_slice_on([3, 5], &sp_data, &metal).unwrap(),
            true,
        )
        .unwrap();
        let lc =
            distillation_kl_loss_sparse_topk(&s_cpu, &sp_ids, &sp_lps, 3, 1.5, div, Some(&mask))
                .unwrap();
        let lg =
            distillation_kl_loss_sparse_topk(&s_gpu, &sp_ids, &sp_lps, 3, 1.5, div, Some(&mask))
                .unwrap();
        lc.backward().unwrap();
        lg.backward().unwrap();
        let label = format!("metal_sparse_{div:?}");
        assert_slice_close_f32(
            &lg.tensor.to_vec().unwrap(),
            lc.tensor.as_slice(),
            1e-4,
            &label,
        );
        assert_slice_close_f32(
            &s_gpu.grad().unwrap().to_vec().unwrap(),
            s_cpu.grad().unwrap().as_slice(),
            1e-4,
            &label,
        );
        assert_eq!(&s_gpu.grad().unwrap().to_vec().unwrap()[5..10], &[0.0; 5]);
    }

    // 4. k == V (no residual tail bucket) across all 3 divergences.
    let kv_data = [0.4_f32, -0.2, 0.9, -0.5, 0.7, 0.1];
    let kv_ids = [0u32, 1, 2, 2, 0, 1];
    let kv_lps = [
        0.2_f32.ln(),
        0.5_f32.ln(),
        0.3_f32.ln(),
        0.6_f32.ln(),
        0.1_f32.ln(),
        0.3_f32.ln(),
    ];
    for div in [
        DivergenceKind::ForwardKl,
        DivergenceKind::ReverseKl,
        DivergenceKind::GeneralizedJsd { beta: 0.6 },
    ] {
        let s_cpu = Var::new(Tensor::from_slice_on([2, 3], &kv_data, &cpu).unwrap(), true).unwrap();
        let s_gpu = Var::new(
            Tensor::from_slice_on([2, 3], &kv_data, &metal).unwrap(),
            true,
        )
        .unwrap();
        let lc =
            distillation_kl_loss_sparse_topk(&s_cpu, &kv_ids, &kv_lps, 3, 2.0, div, None).unwrap();
        let lg =
            distillation_kl_loss_sparse_topk(&s_gpu, &kv_ids, &kv_lps, 3, 2.0, div, None).unwrap();
        lc.backward().unwrap();
        lg.backward().unwrap();
        let label = format!("metal_sparse_kv_{div:?}");
        assert_slice_close_f32(
            &lg.tensor.to_vec().unwrap(),
            lc.tensor.as_slice(),
            1e-4,
            &label,
        );
        assert_slice_close_f32(
            &s_gpu.grad().unwrap().to_vec().unwrap(),
            s_cpu.grad().unwrap().as_slice(),
            1e-4,
            &label,
        );
    }

    // 5. Confident-wrong prediction preserves full non-dividing Forward KL gradient on Metal.
    let cw_gpu = Var::new(
        Tensor::from_slice_on([1, 3], &[50.0_f32, -50.0, 0.0], &metal).unwrap(),
        true,
    )
    .unwrap();
    let l_cw = distillation_kl_loss_sparse_topk(
        &cw_gpu,
        &[1u32],
        &[0.95_f32.ln()],
        1,
        1.0,
        DivergenceKind::ForwardKl,
        None,
    )
    .unwrap();
    l_cw.backward().unwrap();
    assert!(l_cw.tensor.to_vec().unwrap()[0].is_finite());
    assert_slice_close_f32(
        &cw_gpu.grad().unwrap().to_vec().unwrap(),
        &[0.95, -0.95, 0.0],
        1e-4,
        "metal_sparse_cw",
    );

    // 6. ForwardKl with -inf student logit & positive teacher prob yields +inf on live Metal
    //    (verifies IEEE `recip(0.0) == +inf`), while ReverseKl/GeneralizedJsd remain finite.
    let s_ni_data = [0.0_f32, f32::NEG_INFINITY];
    let t_ni_data = [0.0_f32, 0.0];
    let ni_ids = [0u32, 1];
    let ni_lps = [0.5_f32.ln(), 0.5_f32.ln()];
    let s_ni_cpu = Var::new(
        Tensor::from_slice_on([1, 2], &s_ni_data, &cpu).unwrap(),
        false,
    )
    .unwrap();
    let s_ni_gpu = Var::new(
        Tensor::from_slice_on([1, 2], &s_ni_data, &metal).unwrap(),
        false,
    )
    .unwrap();
    let t_ni_cpu = Tensor::from_slice_on([1, 2], &t_ni_data, &cpu).unwrap();
    let t_ni_gpu = Tensor::from_slice_on([1, 2], &t_ni_data, &metal).unwrap();

    let d_fwd =
        distillation_kl_loss_dense(&s_ni_gpu, &t_ni_gpu, 1.0, DivergenceKind::ForwardKl, None)
            .unwrap();
    assert_eq!(d_fwd.tensor.to_vec().unwrap()[0], f32::INFINITY);

    let sp_fwd = distillation_kl_loss_sparse_topk(
        &s_ni_gpu,
        &ni_ids,
        &ni_lps,
        2,
        1.0,
        DivergenceKind::ForwardKl,
        None,
    )
    .unwrap();
    assert_eq!(sp_fwd.tensor.to_vec().unwrap()[0], f32::INFINITY);

    for div in [
        DivergenceKind::ReverseKl,
        DivergenceKind::GeneralizedJsd { beta: 0.5 },
    ] {
        let lc = distillation_kl_loss_dense(&s_ni_cpu, &t_ni_cpu, 1.0, div, None).unwrap();
        let lg = distillation_kl_loss_dense(&s_ni_gpu, &t_ni_gpu, 1.0, div, None).unwrap();
        assert_slice_close_f32(
            &lg.tensor.to_vec().unwrap(),
            lc.tensor.as_slice(),
            1e-4,
            "metal_ni_dense",
        );

        let lsc = distillation_kl_loss_sparse_topk(&s_ni_cpu, &ni_ids, &ni_lps, 2, 1.0, div, None)
            .unwrap();
        let lsg = distillation_kl_loss_sparse_topk(&s_ni_gpu, &ni_ids, &ni_lps, 2, 1.0, div, None)
            .unwrap();
        assert_slice_close_f32(
            &lsg.tensor.to_vec().unwrap(),
            lsc.tensor.as_slice(),
            1e-4,
            "metal_ni_sparse",
        );
    }
}

#[test]
fn metal_chunked_distill_matches_cpu_with_multiple_chunks() {
    use coeus_autograd::Var;
    use coeus_llm::distill::chunked_lm_head_distill_loss_and_grad;

    let cfg = tiny_config(48, false);
    let cpu_model = CausalLm::<f32, MoiraiBackend>::new(cfg.clone(), 314).unwrap();
    let weights_file = sample_path("chunked_distill");
    cpu_model
        .save_trainable_safetensors(&weights_file.0)
        .unwrap();

    let mut metal_model = CausalLm::<f32, MetalBackend>::new(cfg.clone(), 271).unwrap();
    metal_model
        .load_trainable_safetensors(&weights_file.0)
        .unwrap();

    let cpu = MoiraiBackend::new();
    let metal = MetalBackend::default();

    // 11 tokens across chunk_tokens = 4 -> uneven chunks (4, 4, 3) with masked tokens.
    let seq_len = 11usize;
    let d = cfg.hidden_size;
    let hidden_vals: Vec<f32> = (0..seq_len * d)
        .map(|i| (((i * 37) % 101) as f32 - 50.0) * 0.02)
        .collect();
    let anchor_vals: Vec<f32> = (0..seq_len * d)
        .map(|i| (((i * 19 + 7) % 89) as f32 - 44.0) * 0.02)
        .collect();
    let targets: Vec<usize> = (0..seq_len).map(|i| (i * 5 + 3) % cfg.vocab_size).collect();
    let mask = [
        false, true, true, false, // chunk 0: 2 active
        true, true, true, true, // chunk 1: 4 active
        true, false, true, // chunk 2: 2 active
    ];
    let k = 4usize;
    let mut top_ids = Vec::with_capacity(seq_len * k);
    let mut top_lps = Vec::with_capacity(seq_len * k);
    for row in 0..seq_len {
        for j in 0..k {
            top_ids.push(((row * 7 + j * 3) % cfg.vocab_size) as u32);
            top_lps.push((0.35_f32 - j as f32 * 0.08).ln());
        }
    }

    let loss_cfg = HybridDistillationConfig {
        ce_weight: 0.4,
        kd_weight: 0.5,
        anchor_kl_weight: 0.1,
        temperature: 2.0,
        divergence: DivergenceKind::ReverseKl,
        chunk_tokens: 4,
        ..HybridDistillationConfig::default()
    };

    let h_cpu = Var::new(
        Tensor::from_slice_on([1, seq_len, d], &hidden_vals, &cpu).unwrap(),
        true,
    )
    .unwrap();
    let a_cpu = Tensor::from_slice_on([1, seq_len, d], &anchor_vals, &cpu).unwrap();
    let (l_cpu, g_cpu) = chunked_lm_head_distill_loss_and_grad(
        &cpu_model,
        &h_cpu,
        &targets,
        &mask,
        Some((&top_ids, &top_lps, k)),
        Some(&a_cpu),
        &loss_cfg,
        0.5,
    )
    .unwrap();

    let h_gpu = Var::new(
        Tensor::from_slice_on([1, seq_len, d], &hidden_vals, &metal).unwrap(),
        true,
    )
    .unwrap();
    let a_gpu = Tensor::from_slice_on([1, seq_len, d], &anchor_vals, &metal).unwrap();
    let (l_gpu, g_gpu) = chunked_lm_head_distill_loss_and_grad(
        &metal_model,
        &h_gpu,
        &targets,
        &mask,
        Some((&top_ids, &top_lps, k)),
        Some(&a_gpu),
        &loss_cfg,
        0.5,
    )
    .unwrap();

    assert!(l_gpu.is_finite());
    assert!(
        (l_gpu - l_cpu).abs() < 1e-3,
        "chunked hybrid loss mismatch: metal={l_gpu} cpu={l_cpu}"
    );
    assert_slice_close_f32(
        &g_gpu.to_vec().unwrap(),
        g_cpu.as_slice(),
        1e-3,
        "chunked_hidden_grad",
    );

    let lm_cpu = cpu_model.lm_head.as_ref().unwrap().weight.grad().unwrap();
    let lm_gpu = metal_model.lm_head.as_ref().unwrap().weight.grad().unwrap();
    assert_slice_close_f32(
        &lm_gpu.to_vec().unwrap(),
        lm_cpu.as_slice(),
        1e-3,
        "chunked_lm_head_grad",
    );
}

#[test]
fn metal_clip_grad_norm_batched_multi_param_edge_cases() {
    use coeus_autograd::Var;
    use coeus_optim::clip_grad_norm;

    let metal = MetalBackend::default();
    let shapes: Vec<Vec<usize>> = vec![
        vec![1],
        vec![3],
        vec![2, 2],
        vec![2, 3],
        vec![4, 1],
        vec![1, 5],
        vec![3, 3],
        vec![2, 2, 2],
        vec![4],
        vec![2, 4],
        vec![6],
        vec![1, 1, 3],
        vec![5, 2],
        vec![2, 3, 1],
        vec![7],
        vec![2, 2, 3],
    ];
    let params: Vec<Var<f32, MetalBackend>> = shapes
        .iter()
        .map(|s| {
            let n: usize = s.iter().product();
            Var::new(
                Tensor::from_slice_on(s.clone(), &vec![1.0_f32; n], &metal).unwrap(),
                true,
            )
            .unwrap()
        })
        .collect();

    // 1. Normal multi-param clipping matches exact CPU L2 norm.
    let mut sum_sq_ref = 0.0_f64;
    for (idx, (p, s)) in params.iter().zip(shapes.iter()).enumerate() {
        let n: usize = s.iter().product();
        let vals: Vec<f32> = (0..n).map(|j| ((idx + 1) * (j + 1)) as f32 * 0.1).collect();
        for &v in &vals {
            sum_sq_ref += f64::from(v) * f64::from(v);
        }
        p.set_grad(Tensor::from_slice_on(s.clone(), &vals, &metal).unwrap());
    }
    let expected_norm = sum_sq_ref.sqrt() as f32;
    let norm = clip_grad_norm(&params, 1.0_f32).unwrap();
    assert!(
        (norm - expected_norm).abs() / expected_norm < 1e-4,
        "16-param norm mismatch: metal={norm} expected={expected_norm}"
    );
    let expected_scale = 1.0 / expected_norm;
    let g0 = params[0].grad().unwrap().to_vec().unwrap();
    assert!((g0[0] - 0.1 * expected_scale).abs() < 1e-4);

    // 2. All-zero across 16 params (L1 = 0 early exit).
    for (p, s) in params.iter().zip(shapes.iter()) {
        let n: usize = s.iter().product();
        p.set_grad(Tensor::from_slice_on(s.clone(), &vec![0.0_f32; n], &metal).unwrap());
    }
    assert_eq!(clip_grad_norm(&params, 1.0_f32).unwrap(), 0.0);

    // 3. Overflow (`3e25` + `1.0`) falls back to exact dnrm2.
    params[0].set_grad(Tensor::from_slice_on(vec![1], &[3.0e25_f32], &metal).unwrap());
    params[1].set_grad(Tensor::from_slice_on(vec![3], &[4.0e25_f32, 1.0, 0.0], &metal).unwrap());
    let big = clip_grad_norm(&params, 1.0_f32).unwrap();
    assert!(
        big.is_finite() && (big - 5.0e25_f32).abs() / 5.0e25_f32 < 1e-4,
        "big={big}"
    );

    // 4. Tiny `1e-22` subnormal-square triggers L1 check -> exact dnrm2.
    for (p, s) in params.iter().zip(shapes.iter()) {
        let n: usize = s.iter().product();
        p.set_grad(Tensor::from_slice_on(s.clone(), &vec![0.0_f32; n], &metal).unwrap());
    }
    params[3].set_grad(
        Tensor::from_slice_on(vec![2, 3], &[3.0e-22_f32, 0.0, 0.0, 0.0, 0.0, 0.0], &metal).unwrap(),
    );
    params[9].set_grad(
        Tensor::from_slice_on(
            vec![2, 4],
            &[4.0e-22_f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            &metal,
        )
        .unwrap(),
    );
    let tiny = clip_grad_norm(&params, 1.0_f32).unwrap();
    assert!(
        (tiny - 5.0e-22_f32).abs() / 5.0e-22_f32 < 1e-4,
        "tiny={tiny}"
    );

    // 5. Multi-param NaN propagation.
    params[0].set_grad(Tensor::from_slice_on(vec![1], &[1.0_f32], &metal).unwrap());
    params[11]
        .set_grad(Tensor::from_slice_on(vec![1, 1, 3], &[0.0_f32, f32::NAN, 0.0], &metal).unwrap());
    assert!(clip_grad_norm(&params, 1.0_f32).unwrap().is_nan());

    // 6. Pure +Inf (no NaN).
    params[11].set_grad(
        Tensor::from_slice_on(vec![1, 1, 3], &[0.0_f32, f32::INFINITY, 0.0], &metal).unwrap(),
    );
    let inf_norm = clip_grad_norm(&params, 1.0_f32).unwrap();
    assert!(
        inf_norm.is_infinite() && inf_norm.is_sign_positive(),
        "got {inf_norm}"
    );
}

#[test]
fn metal_dora_lskd_jsd_anneal_and_hidden_distill_parity() {
    use coeus_autograd::Var;
    use coeus_llm::distill::{
        compute_hidden_distill_loss, extract_teacher_topk_logits_chunked_with_lskd,
        standardize_logits_rows, DivergenceSchedule, HiddenDistillKind, HiddenDistillProjectors,
    };

    let cpu = MoiraiBackend::new();
    let metal = MetalBackend::default();

    // 1. standardize_logits_rows CPU vs Metal parity.
    let vals: Vec<f32> = (0..(3 * 16))
        .map(|i| ((i as f32) * 0.27).sin() * 4.0)
        .collect();
    let z_cpu = Var::new(Tensor::from_slice_on([3, 16], &vals, &cpu).unwrap(), false).unwrap();
    let z_gpu = Var::new(
        Tensor::from_slice_on([3, 16], &vals, &metal).unwrap(),
        false,
    )
    .unwrap();
    let s_cpu = standardize_logits_rows(&z_cpu, 1e-6).unwrap();
    let s_gpu = standardize_logits_rows(&z_gpu, 1e-6).unwrap();
    assert_slice_close_f32(
        &s_gpu.tensor.to_vec().unwrap(),
        s_cpu.tensor.as_slice(),
        1e-4,
        "metal_lskd_standardize",
    );

    // 2. Hidden distill loss CPU vs Metal parity (both Cosine and NormalizedMse).
    let s_vals: Vec<f32> = (0..(4 * 8)).map(|i| ((i as f32) * 0.13).sin()).collect();
    let t_vals: Vec<f32> = (0..(4 * 8)).map(|i| ((i as f32) * 0.17).cos()).collect();
    let mask = [false, true, true, true];
    let p_cpu = HiddenDistillProjectors::<f32, MoiraiBackend>::new(1, 8, 8, 1).unwrap();
    let p_gpu = HiddenDistillProjectors::<f32, MetalBackend>::new(1, 8, 8, 1).unwrap();
    let hs_cpu = Var::new(
        Tensor::from_slice_on([1, 4, 8], &s_vals, &cpu).unwrap(),
        false,
    )
    .unwrap();
    let hs_gpu = Var::new(
        Tensor::from_slice_on([1, 4, 8], &s_vals, &metal).unwrap(),
        false,
    )
    .unwrap();
    let ht_cpu = Tensor::from_slice_on([1, 4, 8], &t_vals, &cpu).unwrap();
    let ht_gpu = Tensor::from_slice_on([1, 4, 8], &t_vals, &metal).unwrap();
    for kind in [HiddenDistillKind::Cosine, HiddenDistillKind::NormalizedMse] {
        let lc = compute_hidden_distill_loss(
            std::slice::from_ref(&hs_cpu),
            std::slice::from_ref(&ht_cpu),
            &mask,
            &p_cpu,
            kind,
            1e-6,
        )
        .unwrap();
        let lg = compute_hidden_distill_loss(
            std::slice::from_ref(&hs_gpu),
            std::slice::from_ref(&ht_gpu),
            &mask,
            &p_gpu,
            kind,
            1e-6,
        )
        .unwrap();
        assert_slice_close_f32(
            &lg.tensor.to_vec().unwrap(),
            lc.tensor.as_slice(),
            1e-4,
            "metal_hidden_distill",
        );
    }

    // 3. Live Metal DoRA + LSKD + JsdBetaCosine + Anchor-KL convergence.
    let cfg = tiny_config(48, true);
    let teacher = CausalLm::<f32, MetalBackend>::new(cfg.clone(), 501).unwrap();
    let mut student = CausalLm::<f32, MetalBackend>::new(cfg, 502).unwrap();
    student
        .inject_lora(
            &LoraConfig {
                rank: 4,
                alpha: 8.0,
                dropout: 0.0,
                use_dora: true,
                ..LoraConfig::default()
            },
            503,
        )
        .unwrap();
    let inp_ids = vec![1usize, 5, 9, 13, 17, 21, 25, 29];
    let tgt_ids = vec![5usize, 9, 13, 17, 21, 25, 29, 33];
    let ast_mask = vec![false, false, true, true, true, true, true, true];
    let (top_ids, top_lps) =
        extract_teacher_topk_logits_chunked_with_lskd(&teacher, &inp_ids, 8, 2.0, 4, true, 1e-6)
            .unwrap();
    let sample = TrainingSample {
        input_ids: inp_ids,
        target_ids: tgt_ids,
        assistant_mask: ast_mask,
        teacher_top_ids: Some(top_ids),
        teacher_top_logprobs: Some(top_lps),
        top_k: 8,
        teacher_temperature: Some(2.0),
        teacher_logit_standardized: Some(true),
    };
    let mut trainer = DistillationTrainer::new(
        &student,
        TrainerConfig {
            learning_rate: 8e-3,
            min_learning_rate: 1e-3,
            warmup_steps: 1,
            total_steps: 8,
            divergence_schedule: Some(DivergenceSchedule::JsdBetaCosine {
                start_beta: 0.9,
                end_beta: 0.1,
            }),
            loss: HybridDistillationConfig {
                ce_weight: 0.4,
                kd_weight: 0.6,
                anchor_kl_weight: 0.05,
                temperature: 2.0,
                divergence: DivergenceKind::GeneralizedJsd { beta: 0.5 },
                chunk_tokens: 4,
                logit_standardize: true,
                logit_std_eps: 1e-6,
            },
            ..TrainerConfig::default()
        },
    )
    .unwrap();
    let mut losses = Vec::new();
    for _ in 0..8 {
        let m = trainer
            .train_step(&mut student, std::slice::from_ref(&sample))
            .unwrap();
        assert!(m.loss.is_finite() && m.grad_norm.is_finite());
        losses.push(m.loss);
    }
    assert!(
        losses.last().unwrap() < losses.first().unwrap(),
        "expected Metal DoRA+LSKD+JSD loss to decrease: {losses:?}"
    );
}

#[test]
fn metal_unrepeated_gqa_decode_1tier_and_2tier_match_cpu_over_150_tokens() {
    let mut cfg = tiny_config(32, false);
    cfg.max_position_embeddings = 256;
    cfg.qk_norm = true;

    let cpu_model = CausalLm::<f32, MoiraiBackend>::new(cfg.clone(), 701).unwrap();
    let weights_file = sample_path("gqa_decode_150");
    cpu_model
        .save_trainable_safetensors(&weights_file.0)
        .unwrap();
    let mut metal_model = CausalLm::<f32, MetalBackend>::new(cfg, 702).unwrap();
    metal_model
        .load_trainable_safetensors_with_grad(&weights_file.0, false)
        .unwrap();

    let cpu = MoiraiBackend::new();
    let _guard = coeus_autograd::no_grad_guard();

    let prompt: Vec<usize> = vec![1, 4, 7, 10];
    let prompt_u32: Vec<u32> = prompt.iter().map(|&x| x as u32).collect();
    let metal = MetalBackend::default();
    let p_cpu = Tensor::from_slice_on([1, prompt_u32.len()], &prompt_u32, &cpu).unwrap();
    let p_gpu = Tensor::from_slice_on([1, prompt_u32.len()], &prompt_u32, &metal).unwrap();

    let mut cpu_caches = cpu_model.new_kv_caches();
    let mut gpu_caches = metal_model.new_kv_caches();
    let _ = cpu_model
        .forward_hidden_u32(&p_cpu, 0, Some(&mut cpu_caches))
        .unwrap();
    let _ = metal_model
        .forward_hidden_u32(&p_gpu, 0, Some(&mut gpu_caches))
        .unwrap();

    let mut all_toks: Vec<u32> = prompt_u32.clone();
    let mut saw_1tier = false;
    let mut saw_2tier = false;
    // Decode 156 tokens (total seq_len = 160), crossing KV_BLOCK_SIZE=64 twice.
    for step in 0..156usize {
        let pos = prompt.len() + step;
        let tok = (step * 5 + 3) % 32;
        all_toks.push(tok as u32);
        let tok_u32 = Tensor::from_slice_on([1, 1], &[tok as u32], &cpu).unwrap();
        let cpu_l = cpu_model
            .forward_logits_u32(&tok_u32, pos, Some(&mut cpu_caches))
            .unwrap();
        let gpu_l = metal_model
            .forward_logits_single_token(tok, pos, Some(&mut gpu_caches))
            .unwrap();

        let committed = gpu_caches[0].k.as_ref().map_or(0, |t| t.shape()[2]);
        let total = gpu_caches[0].seq_len();
        if committed > 0 && committed < total {
            saw_2tier = true;
        } else if total > 0 {
            saw_1tier = true;
        }

        if matches!(
            step,
            0 | 1 | 58 | 59 | 60 | 61 | 122 | 123 | 124 | 125 | 155
        ) {
            let gpu_vec = gpu_l.tensor.to_vec().unwrap();
            assert_slice_close_f32(
                &gpu_vec,
                cpu_l.tensor.as_slice(),
                1e-4,
                &format!("metal_gqa_decode_pos_{pos}"),
            );
            // Cross-check against uncached full repeat_kv + CausalMask sdp_attention reference.
            if matches!(step, 1 | 60 | 124 | 155) {
                let prefix_t = Tensor::from_slice_on([1, all_toks.len()], &all_toks, &cpu).unwrap();
                let ref_all = cpu_model.forward_logits_u32(&prefix_t, 0, None).unwrap();
                let v = cfg_vocab_size(&cpu_model);
                let ref_last = ref_all
                    .tensor
                    .slice(&[(0, 1), (pos, pos + 1), (0, v)])
                    .to_contiguous_on(&cpu)
                    .unwrap();
                assert_slice_close_f32(
                    &gpu_vec,
                    ref_last.as_slice(),
                    1e-4,
                    &format!("metal_gqa_decode_vs_uncached_pos_{pos}"),
                );
            }
        }
    }
    assert!(
        saw_1tier && saw_2tier,
        "expected both 1-tier and 2-tier on Metal"
    );
}

fn cfg_vocab_size(model: &CausalLm<f32, MoiraiBackend>) -> usize {
    model.config.vocab_size
}

#[test]
fn metal_auto_merged_dora_generation_matches_unmerged_dora() {
    use coeus_llm::generate_with_metrics;

    let mut cfg = tiny_config(32, false);
    cfg.max_position_embeddings = 64;
    let base_cpu = CausalLm::<f32, MoiraiBackend>::new(cfg.clone(), 801).unwrap();
    let base_file = sample_path("dora_merge_base");
    base_cpu.save_trainable_safetensors(&base_file.0).unwrap();

    let mut dora_src = CausalLm::<f32, MoiraiBackend>::new(cfg.clone(), 801).unwrap();
    dora_src
        .inject_lora(
            &LoraConfig {
                rank: 4,
                alpha: 8.0,
                use_dora: true,
                ..LoraConfig::default()
            },
            802,
        )
        .unwrap();
    for (idx, p) in dora_src.trainable_vars_mut().into_iter().enumerate() {
        let n = p.tensor.numel();
        let shape = p.tensor.shape_cloned();
        if idx % 3 == 1 {
            let vals: Vec<f32> = (0..n)
                .map(|j| ((j + idx) as f32 * 0.17).sin() * 0.25)
                .collect();
            p.tensor = Tensor::from_slice(shape, &vals).unwrap();
        } else if idx % 3 == 2 {
            let vals: Vec<f32> = p.tensor.as_slice().iter().map(|&v| v * 1.12).collect();
            p.tensor = Tensor::from_slice(shape, &vals).unwrap();
        }
    }
    let ad_file = sample_path("dora_merge_adapter");
    dora_src.save_trainable_safetensors(&ad_file.0).unwrap();

    let mut unmerged = CausalLm::<f32, MetalBackend>::new(cfg.clone(), 803).unwrap();
    unmerged
        .load_trainable_safetensors_with_grad(&base_file.0, false)
        .unwrap();
    unmerged
        .load_adapter_safetensors_with_grad(&ad_file.0, false)
        .unwrap();
    for p in unmerged.trainable_named_parameters() {
        assert!(
            p.var.grad.is_none(),
            "Metal inference adapter load must not allocate GradBuffer for '{}'",
            p.name
        );
    }

    let mut merged = CausalLm::<f32, MetalBackend>::new(cfg, 804).unwrap();
    merged
        .load_trainable_safetensors_with_grad(&base_file.0, false)
        .unwrap();
    merged
        .load_adapter_safetensors_with_grad(&ad_file.0, false)
        .unwrap();
    merged.merge_adapters().unwrap();
    assert!(!merged.lora_active);

    {
        let _guard = coeus_autograd::no_grad_guard();
        let lu = unmerged.forward_logits_single_token(5, 0, None).unwrap();
        let lm = merged.forward_logits_single_token(5, 0, None).unwrap();
        assert_slice_close_f32(
            &lm.tensor.to_vec().unwrap(),
            &lu.tensor.to_vec().unwrap(),
            1e-4,
            "metal_dora_merged_vs_unmerged_logits",
        );
    }

    let prompt = vec![0usize, 3, 6, 9];
    let gen_cfg = GenerationConfig {
        max_new_tokens: 12,
        temperature: 0.0,
        repetition_penalty: 1.0,
        ..GenerationConfig::default()
    };
    let out_u = generate_with_metrics(&unmerged, &prompt, &gen_cfg).unwrap();
    let out_m = generate_with_metrics(&merged, &prompt, &gen_cfg).unwrap();
    assert_eq!(out_u.tokens, out_m.tokens);
    assert!(out_m.decode_ms >= 0.0 && out_m.tok_per_sec >= 0.0);
}

#[test]
fn metal_fused_rmsnorm_rope_swiglu_f32_and_f16_match_reference() {
    use coeus_nn::{Module, RMSNorm, RotaryEmbedding};
    use eunomia::F16;

    let cpu = MoiraiBackend::new();
    let metal = MetalBackend::default();
    let _no_grad = coeus_autograd::no_grad_guard();

    // 1. RMSNorm f32 parity (fused GPU vs CPU reference).
    let x_data: Vec<f32> = (0..64).map(|i| (i as f32) * 0.25 - 8.0).collect();
    let w_data: Vec<f32> = (0..16).map(|i| 0.5 + (i as f32) * 0.1).collect();
    let x_c = coeus_autograd::Var::new(
        Tensor::from_slice_on([2, 2, 16], &x_data, &cpu).unwrap(),
        false,
    )
    .unwrap();
    let w_c = coeus_autograd::Var::new(Tensor::from_slice_on([16], &w_data, &cpu).unwrap(), false)
        .unwrap();
    let x_g = coeus_autograd::Var::new(
        Tensor::from_slice_on([2, 2, 16], &x_data, &metal).unwrap(),
        false,
    )
    .unwrap();
    let w_g =
        coeus_autograd::Var::new(Tensor::from_slice_on([16], &w_data, &metal).unwrap(), false)
            .unwrap();

    let norm_c = RMSNorm::from_parts(w_c, 1e-6).unwrap();
    let norm_g = RMSNorm::from_parts(w_g, 1e-6).unwrap();
    let out_c = norm_c.forward(&x_c).unwrap();
    let out_g = norm_g.forward(&x_g).unwrap();
    assert_slice_close_f32(
        &out_g.tensor.to_vec().unwrap(),
        out_c.tensor.as_slice(),
        1e-5,
        "metal_fused_rmsnorm_f32",
    );

    // 2. RoPE f32 heads-first and seq_len==1 parity (fused GPU vs CPU reference).
    let rope_c = RotaryEmbedding::<f32, MoiraiBackend>::new(32, 8, 10_000.0).unwrap();
    let rope_g = RotaryEmbedding::<f32, MetalBackend>::new(32, 8, 10_000.0).unwrap();
    let rq_data: Vec<f32> = (0..96)
        .map(|i| ((i * 13) % 29) as f32 * 0.1 - 1.2)
        .collect();
    // [B=2, H=2, S=3, D=8]
    let rq_c = coeus_autograd::Var::new(
        Tensor::from_slice_on([2, 2, 3, 8], &rq_data, &cpu).unwrap(),
        false,
    )
    .unwrap();
    let rq_g = coeus_autograd::Var::new(
        Tensor::from_slice_on([2, 2, 3, 8], &rq_data, &metal).unwrap(),
        false,
    )
    .unwrap();
    let r_out_c = rope_c.forward_heads_first_with_offset(&rq_c, 5).unwrap();
    let r_out_g = rope_g.forward_heads_first_with_offset(&rq_g, 5).unwrap();
    let r_out_c_vec = r_out_c.tensor.to_vec().unwrap();
    assert_slice_close_f32(
        &r_out_g.tensor.to_vec().unwrap(),
        &r_out_c_vec,
        1e-5,
        "metal_fused_rope_heads_first_f32",
    );
    // [B=2, S=1, H=2, D=8]
    let rs_data = &rq_data[..32];
    let rs_c = coeus_autograd::Var::new(
        Tensor::from_slice_on([2, 1, 2, 8], rs_data, &cpu).unwrap(),
        false,
    )
    .unwrap();
    let rs_g = coeus_autograd::Var::new(
        Tensor::from_slice_on([2, 1, 2, 8], rs_data, &metal).unwrap(),
        false,
    )
    .unwrap();
    let rs_out_c = rope_c.forward_with_offset(&rs_c, 7).unwrap();
    let rs_out_g = rope_g.forward_with_offset(&rs_g, 7).unwrap();
    assert_slice_close_f32(
        &rs_out_g.tensor.to_vec().unwrap(),
        rs_out_c.tensor.as_slice(),
        1e-5,
        "metal_fused_rope_seq1_f32",
    );

    // 3. SwiGLU f32 parity via `try_swiglu_storage`.
    let gate_data: Vec<f32> = (0..32).map(|i| (i as f32) * 0.2 - 3.0).collect();
    let up_data: Vec<f32> = (0..32).map(|i| (i as f32) * 0.15 - 2.0).collect();
    let g_buf = Tensor::from_slice_on([2, 16], &gate_data, &metal).unwrap();
    let u_buf = Tensor::from_slice_on([2, 16], &up_data, &metal).unwrap();
    let sw_buf =
        coeus_ops::ElementwiseOps::try_swiglu_storage(&metal, g_buf.storage(), u_buf.storage(), 32)
            .expect("Metal must provide fused SwiGLU")
            .unwrap();
    let sw_t: Tensor<f32, MetalBackend> =
        Tensor::from_raw_parts(sw_buf, coeus_core::Layout::new([2, 16].into()));
    let sw_ref: Vec<f32> = gate_data
        .iter()
        .zip(&up_data)
        .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
        .collect();
    assert_slice_close_f32(
        &sw_t.to_vec().unwrap(),
        &sw_ref,
        1e-5,
        "metal_fused_swiglu_f32",
    );

    if !coeus_metal::metal_supports_f16().unwrap_or(false) {
        return;
    }

    // 4. F16 RMSNorm with |x| > 256 (x^2 > 65504 overflows F16 without f32 accumulation!).
    let big_x: Vec<f32> = (0..32)
        .map(|i| if i % 2 == 0 { 400.0 } else { -300.0 })
        .collect();
    let big_x_f16: Vec<F16> = big_x.iter().map(|&v| F16::from_f64(f64::from(v))).collect();
    let w_f16: Vec<F16> = w_data
        .iter()
        .map(|&v| F16::from_f64(f64::from(v)))
        .collect();
    let bx_g = coeus_autograd::Var::new(
        Tensor::from_slice_on([2, 16], &big_x_f16, &metal).unwrap(),
        false,
    )
    .unwrap();
    let bw_g =
        coeus_autograd::Var::new(Tensor::from_slice_on([16], &w_f16, &metal).unwrap(), false)
            .unwrap();
    let bnorm_g = RMSNorm::from_parts(bw_g, 1e-6).unwrap();
    let bout_g = bnorm_g.forward(&bx_g).unwrap().tensor.to_vec().unwrap();
    let rms_expected = ((400.0_f64 * 400.0 + 300.0 * 300.0) * 0.5 + 1e-6).sqrt();
    for (i, &val) in bout_g.iter().enumerate() {
        let got = val.to_f64();
        assert!(
            got.is_finite(),
            "F16 large RMSNorm produced non-finite at {i}: {got}"
        );
        let exp = (f64::from(big_x[i]) / rms_expected) * f64::from(w_data[i % 16]);
        assert!(
            (got - exp).abs() < 2e-2,
            "F16 large RMSNorm mismatch at {i}: got={got} exp={exp}"
        );
    }

    // 5. F16 RoPE (heads-first and seq_len==1) & SwiGLU / SwiGluMlp parity vs f32 reference.
    let rq_f16: Vec<F16> = rq_data
        .iter()
        .map(|&v| F16::from_f64(f64::from(v)))
        .collect();
    let rope_g16 = RotaryEmbedding::<F16, MetalBackend>::new(32, 8, 10_000.0).unwrap();
    let rq_g16 = coeus_autograd::Var::new(
        Tensor::from_slice_on([2, 2, 3, 8], &rq_f16, &metal).unwrap(),
        false,
    )
    .unwrap();
    let r_out_g16: Vec<f32> = rope_g16
        .forward_heads_first_with_offset(&rq_g16, 5)
        .unwrap()
        .tensor
        .to_vec()
        .unwrap()
        .into_iter()
        .map(|v| v.to_f64() as f32)
        .collect();
    assert_slice_close_f32(&r_out_g16, &r_out_c_vec, 2e-2, "metal_fused_rope_f16");

    let rs_f16: Vec<F16> = rs_data
        .iter()
        .map(|&v| F16::from_f64(f64::from(v)))
        .collect();
    let rs_g16 = coeus_autograd::Var::new(
        Tensor::from_slice_on([2, 1, 2, 8], &rs_f16, &metal).unwrap(),
        false,
    )
    .unwrap();
    let rs_out_g16: Vec<f32> = rope_g16
        .forward_with_offset(&rs_g16, 7)
        .unwrap()
        .tensor
        .to_vec()
        .unwrap()
        .into_iter()
        .map(|v| v.to_f64() as f32)
        .collect();
    assert_slice_close_f32(
        &rs_out_g16,
        rs_out_c.tensor.as_slice(),
        2e-2,
        "metal_fused_rope_seq1_f16",
    );

    let gate_f16: Vec<F16> = gate_data
        .iter()
        .map(|&v| F16::from_f64(f64::from(v)))
        .collect();
    let up_f16: Vec<F16> = up_data
        .iter()
        .map(|&v| F16::from_f64(f64::from(v)))
        .collect();
    let g16_buf = Tensor::from_slice_on([2, 16], &gate_f16, &metal).unwrap();
    let u16_buf = Tensor::from_slice_on([2, 16], &up_f16, &metal).unwrap();
    let sw16_buf = coeus_ops::ElementwiseOps::try_swiglu_storage(
        &metal,
        g16_buf.storage(),
        u16_buf.storage(),
        32,
    )
    .expect("Metal must provide fused F16 SwiGLU")
    .unwrap();
    let sw16_t: Tensor<F16, MetalBackend> =
        Tensor::from_raw_parts(sw16_buf, coeus_core::Layout::new([2, 16].into()));
    let sw16_host: Vec<f32> = sw16_t
        .to_vec()
        .unwrap()
        .into_iter()
        .map(|v: F16| v.to_f64() as f32)
        .collect();
    assert_slice_close_f32(&sw16_host, &sw_ref, 2e-2, "metal_fused_swiglu_f16");

    // Verify `SwiGluMlp::forward` in F16 on Metal matches CPU f32 reference.
    let mlp_cpu = coeus_llm::SwiGluMlp::<f32, MoiraiBackend>::new(8, 16, 1234).unwrap();
    let to_f16_var = |v: &coeus_autograd::Var<f32, MoiraiBackend>| {
        let vals: Vec<F16> = v
            .tensor
            .as_slice()
            .iter()
            .map(|&x| F16::from_f64(f64::from(x)))
            .collect();
        coeus_autograd::Var::new(
            Tensor::from_slice_on(v.tensor.shape_cloned(), &vals, &metal).unwrap(),
            false,
        )
        .unwrap()
    };
    let as_linear_f16 = |m: &coeus_llm::MaybeLoraLinear<f32, MoiraiBackend>| match m {
        coeus_llm::MaybeLoraLinear::Base(l) => {
            coeus_llm::MaybeLoraLinear::Base(Box::new(coeus_nn::Linear {
                weight: to_f16_var(&l.weight),
                bias: None,
            }))
        }
        coeus_llm::MaybeLoraLinear::Lora(_) => unreachable!("fresh SwiGluMlp uses Base"),
    };
    let mlp_f16 = coeus_llm::SwiGluMlp::<F16, MetalBackend> {
        gate_proj: as_linear_f16(&mlp_cpu.gate_proj),
        up_proj: as_linear_f16(&mlp_cpu.up_proj),
        down_proj: as_linear_f16(&mlp_cpu.down_proj),
        packed_gate_up: None,
    };
    let mx_vals: Vec<f32> = (0..24).map(|i| (i as f32) * 0.1 - 1.1).collect();
    let mx_f16: Vec<F16> = mx_vals
        .iter()
        .map(|&x| F16::from_f64(f64::from(x)))
        .collect();
    let mx_c = coeus_autograd::Var::new(
        Tensor::from_slice_on([1, 3, 8], &mx_vals, &cpu).unwrap(),
        false,
    )
    .unwrap();
    let mx_g = coeus_autograd::Var::new(
        Tensor::from_slice_on([1, 3, 8], &mx_f16, &metal).unwrap(),
        false,
    )
    .unwrap();
    let my_c = mlp_cpu.forward(&mx_c).unwrap();
    let my_g: Vec<f32> = mlp_f16
        .forward(&mx_g)
        .unwrap()
        .tensor
        .to_vec()
        .unwrap()
        .into_iter()
        .map(|v| v.to_f64() as f32)
        .collect();
    assert_slice_close_f32(&my_g, my_c.tensor.as_slice(), 2e-2, "metal_swiglu_mlp_f16");
}

#[test]
fn metal_argmax_unchecked_gather_and_batched_decode_match_cpu() {
    use coeus_core::ComputeBackend;
    use coeus_ops::{BatchControlOps, ReductionOps};

    let cpu = MoiraiBackend::new();
    let metal = MetalBackend::default();

    // 1. Greedy argmax tie-breaking (lowest index wins) on f32 and F16.
    let logits_data = vec![-2.0_f32, 3.5, 1.0, 3.5, -1.0, 0.25, 2.0, 2.0];
    let lg = Tensor::from_slice_on([2, 4], &logits_data, &metal).unwrap();
    let idx_buf = metal
        .try_argmax_last_dim_u32(lg.storage(), 2, 4)
        .expect("Metal must provide GPU argmax")
        .unwrap();
    let mut got_idx = [0_u32; 2];
    metal.copy_to_host(&idx_buf, &mut got_idx).unwrap();
    assert_eq!(got_idx, [1, 2]);

    if coeus_metal::metal_supports_f16().unwrap_or(false) {
        let logits_f16: Vec<eunomia::F16> = logits_data
            .iter()
            .map(|&v| eunomia::F16::from_f64(f64::from(v)))
            .collect();
        let lg16 = Tensor::from_slice_on([2, 4], &logits_f16, &metal).unwrap();
        let idx16_buf = metal
            .try_argmax_last_dim_u32(lg16.storage(), 2, 4)
            .expect("Metal must provide GPU F16 argmax")
            .unwrap();
        let mut got_idx16 = [0_u32; 2];
        metal.copy_to_host(&idx16_buf, &mut got_idx16).unwrap();
        assert_eq!(got_idx16, [1, 2], "F16 argmax must return lowest-index max");
    }

    // 2. Unchecked embedding gather matches checked CPU gather.
    let table_data: Vec<f32> = (0..24).map(|i| (i as f32) * 0.5 - 3.0).collect();
    let indices_data: Vec<u32> = vec![0, 5, 2, 5, 1];
    let tc = Tensor::from_slice_on([6, 4], &table_data, &cpu).unwrap();
    let ic = Tensor::from_slice_on([5], &indices_data, &cpu).unwrap();
    let tg = Tensor::from_slice_on([6, 4], &table_data, &metal).unwrap();
    let ig = Tensor::from_slice_on([5], &indices_data, &metal).unwrap();
    let out_c = coeus_ops::embedding_on_device(&tc, &ic, &cpu).unwrap();
    let out_g = metal
        .with_batch(|b| coeus_ops::embedding_on_device_unchecked(&tg, &ig, b))
        .unwrap();
    assert_slice_close_f32(
        &out_g.to_vec().unwrap(),
        out_c.as_slice(),
        1e-6,
        "metal_unchecked_gather",
    );

    // 3. Deferred batched greedy generation matches CPU exactly.
    let cfg = tiny_config(32, false);
    let cpu_model = CausalLm::<f32, MoiraiBackend>::new(cfg.clone(), 912).unwrap();
    let weights_file = sample_path("batched_gen");
    cpu_model
        .save_trainable_safetensors(&weights_file.0)
        .unwrap();
    let mut metal_model = CausalLm::<f32, MetalBackend>::new(cfg, 913).unwrap();
    metal_model
        .load_trainable_safetensors_with_grad(&weights_file.0, false)
        .unwrap();
    let prompt = vec![1usize, 4, 2, 7];
    let gen_cfg = GenerationConfig {
        max_new_tokens: 10,
        temperature: 0.0,
        repetition_penalty: 1.0,
        ..GenerationConfig::default()
    };
    let cpu_out = generate_with_metrics(&cpu_model, &prompt, &gen_cfg).unwrap();
    let metal_out = generate_with_metrics(&metal_model, &prompt, &gen_cfg).unwrap();
    assert_eq!(metal_out.tokens, cpu_out.tokens);
}

#[test]
fn metal_f16_causal_lm_prefill_decode_and_safetensors_roundtrip() {
    if !coeus_metal::metal_supports_f16().unwrap_or(false) {
        return;
    }
    let dir_guard = TempDirGuard::create("f16_rt");
    let dir = &dir_guard.0;

    let cfg = tiny_config(32, false);
    let cfg_json = serde_json::json!({
        "model_type": "qwen3",
        "vocab_size": cfg.vocab_size,
        "hidden_size": cfg.hidden_size,
        "intermediate_size": cfg.intermediate_size,
        "num_hidden_layers": cfg.num_hidden_layers,
        "num_attention_heads": cfg.num_attention_heads,
        "num_key_value_heads": cfg.num_key_value_heads,
        "head_dim": cfg.head_dim,
        "max_position_embeddings": cfg.max_position_embeddings,
        "rms_norm_eps": cfg.rms_norm_eps,
        "rope_theta": cfg.rope_theta,
        "tie_word_embeddings": cfg.tie_word_embeddings,
        "attention_bias": cfg.attention_bias,
        "qk_norm": cfg.qk_norm,
    });
    std::fs::write(
        dir.join("config.json"),
        serde_json::to_string_pretty(&cfg_json).unwrap(),
    )
    .unwrap();

    let cpu_model = CausalLm::<f32, MoiraiBackend>::new(cfg, 955).unwrap();
    cpu_model
        .save_trainable_safetensors(&dir.join("model.safetensors"))
        .unwrap();

    let metal_f16 =
        CausalLm::<eunomia::F16, MetalBackend>::from_safetensors_dir_inference(dir).unwrap();
    let prompt = vec![0usize, 3, 5, 2];
    let gen_cfg = GenerationConfig {
        max_new_tokens: 6,
        temperature: 0.0,
        repetition_penalty: 1.0,
        ..GenerationConfig::default()
    };
    let cpu_out = generate_with_metrics(&cpu_model, &prompt, &gen_cfg).unwrap();
    let f16_out = generate_with_metrics(&metal_f16, &prompt, &gen_cfg).unwrap();
    assert_eq!(f16_out.tokens.len(), cpu_out.tokens.len());
    assert!(f16_out.prefill_ms > 0.0);

    let _no_grad = coeus_autograd::no_grad_guard();
    let cpu = MoiraiBackend::new();
    let metal = MetalBackend::default();
    let prompt_i32: Vec<i32> = prompt.iter().map(|&id| id as i32).collect();
    let c_ids = Tensor::from_slice_on([1, prompt_i32.len()], &prompt_i32, &cpu).unwrap();
    let g_ids = Tensor::from_slice_on([1, prompt_i32.len()], &prompt_i32, &metal).unwrap();
    let mut c_cache = cpu_model.new_kv_caches();
    let mut g_cache = metal_f16.new_kv_caches();
    let c_logits = cpu_model
        .forward_logits(&c_ids, 0, Some(&mut c_cache))
        .unwrap();
    let g_logits = metal_f16
        .forward_logits(&g_ids, 0, Some(&mut g_cache))
        .unwrap();
    let g_f32: Vec<f32> = g_logits
        .tensor
        .to_vec()
        .unwrap()
        .into_iter()
        .map(|v| v.to_f64() as f32)
        .collect();
    assert!(g_f32.iter().all(|v| v.is_finite()));
    assert_slice_close_f32(
        &g_f32,
        c_logits.tensor.as_slice(),
        5e-2,
        "metal_f16_prefill_logits_vs_cpu_f32",
    );
}

#[test]
fn metal_f16_decode_crossing_kv_block_64_stays_finite_and_matches_cpu() {
    if !coeus_metal::metal_supports_f16().unwrap_or(false) {
        return;
    }
    let dir_guard = TempDirGuard::create("f16_kv64");
    let dir = &dir_guard.0;

    let mut cfg = tiny_config(32, false);
    cfg.max_position_embeddings = 128;
    let cfg_json = serde_json::json!({
        "model_type": "qwen3",
        "vocab_size": cfg.vocab_size,
        "hidden_size": cfg.hidden_size,
        "intermediate_size": cfg.intermediate_size,
        "num_hidden_layers": cfg.num_hidden_layers,
        "num_attention_heads": cfg.num_attention_heads,
        "num_key_value_heads": cfg.num_key_value_heads,
        "head_dim": cfg.head_dim,
        "max_position_embeddings": cfg.max_position_embeddings,
        "rms_norm_eps": cfg.rms_norm_eps,
        "rope_theta": cfg.rope_theta,
        "tie_word_embeddings": cfg.tie_word_embeddings,
        "attention_bias": cfg.attention_bias,
        "qk_norm": cfg.qk_norm,
    });
    std::fs::write(
        dir.join("config.json"),
        serde_json::to_string_pretty(&cfg_json).unwrap(),
    )
    .unwrap();

    let cpu_model = CausalLm::<f32, MoiraiBackend>::new(cfg, 977).unwrap();
    cpu_model
        .save_trainable_safetensors(&dir.join("model.safetensors"))
        .unwrap();
    let metal_f16 =
        CausalLm::<eunomia::F16, MetalBackend>::from_safetensors_dir_inference(dir).unwrap();

    let _no_grad = coeus_autograd::no_grad_guard();
    let cpu = MoiraiBackend::new();
    let metal = MetalBackend::default();
    let prompt_u32 = [1_u32, 4, 7, 10];
    let p_cpu = Tensor::from_slice_on([1, prompt_u32.len()], &prompt_u32, &cpu).unwrap();
    let p_gpu = Tensor::from_slice_on([1, prompt_u32.len()], &prompt_u32, &metal).unwrap();

    let mut cpu_caches = cpu_model.new_kv_caches();
    let mut gpu_caches = metal_f16.new_kv_caches();
    let _ = cpu_model
        .forward_hidden_u32(&p_cpu, 0, Some(&mut cpu_caches))
        .unwrap();
    let _ = metal_f16
        .forward_hidden_u32(&p_gpu, 0, Some(&mut gpu_caches))
        .unwrap();

    let mut saw_2tier = false;
    // Decode 66 tokens (total seq_k = 70 > KV_BLOCK_SIZE = 64).
    for step in 0..66usize {
        let pos = prompt_u32.len() + step;
        let tok = (step * 7 + 2) % 30;
        let cpu_l = cpu_model
            .forward_logits_single_token(tok, pos, Some(&mut cpu_caches))
            .unwrap();
        let gpu_l = metal_f16
            .forward_logits_single_token(tok, pos, Some(&mut gpu_caches))
            .unwrap();

        let committed = gpu_caches[0].k.as_ref().map_or(0, |t| t.shape()[2]);
        let total = gpu_caches[0].seq_len();
        if committed > 0 && committed < total {
            saw_2tier = true;
        }
        if matches!(step, 0 | 59 | 60 | 61 | 65) {
            let gpu_f32: Vec<f32> = gpu_l
                .tensor
                .to_vec()
                .unwrap()
                .into_iter()
                .map(|v| v.to_f64() as f32)
                .collect();
            assert_slice_close_f32(
                &gpu_f32,
                cpu_l.tensor.as_slice(),
                5e-2,
                &format!("metal_f16_kv64_decode_pos_{pos}"),
            );
        }
    }
    assert!(
        saw_2tier,
        "expected F16 decode to cross KV_BLOCK_SIZE=64 into 2-tier cache"
    );

    // Verify exact, overflow-free F16 cat+max_axis on Metal for extreme/infinite pairs.
    for (av, bv, expected) in [
        (-35_000.0_f64, 35_000.0_f64, 35_000.0_f64),
        (65_504.0_f64, -32_768.0_f64, 65_504.0_f64),
        (65_504.0_f64, -64.0625_f64, 65_504.0_f64),
        (f64::NEG_INFINITY, 1.0_f64, 1.0_f64),
        (f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY),
    ] {
        let af = eunomia::F16::from_f64(av);
        let bf = eunomia::F16::from_f64(bv);
        let ef = eunomia::F16::from_f64(expected);
        let a = Tensor::from_slice_on([1, 1, 1], &[af], &metal).unwrap();
        let b = Tensor::from_slice_on([1, 1, 1], &[bf], &metal).unwrap();
        let stacked_ab = coeus_ops::cat_on_device(&[&a, &b], 2).unwrap();
        let max_ab = coeus_ops::max_axis(&stacked_ab, 2, &metal)
            .unwrap()
            .to_vec()
            .unwrap();
        let stacked_ba = coeus_ops::cat_on_device(&[&b, &a], 2).unwrap();
        let max_ba = coeus_ops::max_axis(&stacked_ba, 2, &metal)
            .unwrap()
            .to_vec()
            .unwrap();
        assert_eq!(
            max_ab[0].to_bits(),
            ef.to_bits(),
            "Metal F16 cat+max_axis({av}, {bv}): got={}, expected={expected}",
            max_ab[0].to_f64()
        );
        assert_eq!(
            max_ba[0].to_bits(),
            ef.to_bits(),
            "Metal F16 cat+max_axis({bv}, {av}): got={}, expected={expected}",
            max_ba[0].to_f64()
        );
    }
}

#[test]
fn metal_subgroups_query_and_cli_dtype_f16_smoke() {
    let _has_subgroups = coeus_metal::metal_supports_subgroups().unwrap();

    // Verify `--help` documents `--dtype f32|f16` and invalid invocations report exact errors.
    let help = std::process::Command::new(env!("CARGO_BIN_EXE_coeus-llm"))
        .args(["generate", "--help"])
        .output()
        .unwrap();
    assert!(help.status.success());
    let stdout = String::from_utf8_lossy(&help.stdout);
    assert!(stdout.contains("--dtype f32|f16"), "help output: {stdout}");
    assert!(
        stdout.contains("--repetition-penalty <f64>"),
        "help output: {stdout}"
    );

    let bad_rep = std::process::Command::new(env!("CARGO_BIN_EXE_coeus-llm"))
        .args([
            "generate",
            "--prompt",
            "hi",
            "--scratch",
            "--repetition-penalty",
            "0.0",
        ])
        .output()
        .unwrap();
    assert!(!bad_rep.status.success());
    let bad_rep_err = String::from_utf8_lossy(&bad_rep.stderr);
    assert!(
        bad_rep_err.contains("--repetition-penalty must be finite and > 0"),
        "unexpected stderr for bad --repetition-penalty: {bad_rep_err}"
    );

    let bad = std::process::Command::new(env!("CARGO_BIN_EXE_coeus-llm"))
        .args(["generate", "--prompt", "hi", "--scratch", "--dtype", "bf16"])
        .output()
        .unwrap();
    assert!(!bad.status.success());
    let bad_err = String::from_utf8_lossy(&bad.stderr);
    assert!(
        bad_err.contains("unsupported dtype 'bf16' (expected 'f32', 'f16', 'q4', or 'q8')"),
        "unexpected stderr for bad --dtype: {bad_err}"
    );

    let scratch_f16 = std::process::Command::new(env!("CARGO_BIN_EXE_coeus-llm"))
        .args([
            "generate",
            "--prompt",
            "hi",
            "--scratch",
            "--dtype",
            "f16",
            "--device",
            "metal",
        ])
        .output()
        .unwrap();
    assert!(!scratch_f16.status.success());
    let scratch_err = String::from_utf8_lossy(&scratch_f16.stderr);
    assert!(
        scratch_err
            .contains("--scratch requires --dtype f32; pass --model-dir <dir> for --dtype f16"),
        "unexpected stderr for --scratch --dtype f16: {scratch_err}"
    );

    let no_merge_f16 = std::process::Command::new(env!("CARGO_BIN_EXE_coeus-llm"))
        .args([
            "generate",
            "--prompt",
            "hi",
            "--scratch",
            "--adapter",
            "/tmp/nonexistent_adapter.safetensors",
            "--no-merge-adapter",
            "--dtype",
            "f16",
            "--device",
            "metal",
        ])
        .output()
        .unwrap();
    assert!(!no_merge_f16.status.success());
    let no_merge_err = String::from_utf8_lossy(&no_merge_f16.stderr);
    assert!(
        no_merge_err.contains(
            "--no-merge-adapter requires --dtype f32; F16/Q4/Q8 adapter inference always merges in f32 before casting/quantizing"
        ),
        "unexpected stderr for --no-merge-adapter --dtype f16: {no_merge_err}"
    );

    if coeus_metal::metal_supports_f16().unwrap_or(false) {
        let dir_guard = TempDirGuard::create("cli_f16");
        let dir = &dir_guard.0;
        let cfg = tiny_config(32, false);
        let cfg_json = serde_json::json!({
            "model_type": "qwen3",
            "vocab_size": cfg.vocab_size,
            "hidden_size": cfg.hidden_size,
            "intermediate_size": cfg.intermediate_size,
            "num_hidden_layers": cfg.num_hidden_layers,
            "num_attention_heads": cfg.num_attention_heads,
            "num_key_value_heads": cfg.num_key_value_heads,
            "head_dim": cfg.head_dim,
            "max_position_embeddings": cfg.max_position_embeddings,
            "rms_norm_eps": cfg.rms_norm_eps,
            "rope_theta": cfg.rope_theta,
            "tie_word_embeddings": cfg.tie_word_embeddings,
            "attention_bias": cfg.attention_bias,
            "qk_norm": cfg.qk_norm,
        });
        std::fs::write(
            dir.join("config.json"),
            serde_json::to_string_pretty(&cfg_json).unwrap(),
        )
        .unwrap();
        let tok_json = serde_json::json!({
            "added_tokens": [
                { "id": 0, "content": "<bos>", "special": true },
                { "id": 1, "content": "<eos>", "special": true },
                { "id": 2, "content": "<unk>", "special": true }
            ],
            "model": {
                "vocab": {
                    "<bos>": 0,
                    "<eos>": 1,
                    "<unk>": 2,
                    "h": 3,
                    "i": 4,
                    "U": 5,
                    "S": 6,
                    "R": 7,
                    ":": 8,
                    " ": 9,
                    "A": 10,
                    "T": 11,
                    "\n": 12
                },
                "merges": []
            }
        });
        std::fs::write(
            dir.join("tokenizer.json"),
            serde_json::to_string(&tok_json).unwrap(),
        )
        .unwrap();
        let cpu_model = CausalLm::<f32, MoiraiBackend>::new(cfg, 991).unwrap();
        cpu_model
            .save_trainable_safetensors(&dir.join("model.safetensors"))
            .unwrap();

        let run = std::process::Command::new(env!("CARGO_BIN_EXE_coeus-llm"))
            .args([
                "generate",
                "--model-dir",
                dir.to_str().unwrap(),
                "--prompt",
                "hi",
                "--max-new-tokens",
                "2",
                "--temperature",
                "0.0",
                "--dtype",
                "f16",
                "--device",
                "metal",
            ])
            .output()
            .unwrap();
        assert!(
            run.status.success(),
            "CLI f16 generate failed: stderr={}",
            String::from_utf8_lossy(&run.stderr)
        );
        let run_out = String::from_utf8_lossy(&run.stdout);
        assert!(
            run_out.contains("device=metal") && run_out.contains("dtype=f16"),
            "unexpected CLI f16 output: {run_out}"
        );

        // Save a real LoRA adapter and verify live CLI `--adapter --dtype f16 --device metal`
        // AND `merge-adapter --dtype f16` end-to-end.
        let mut lora_cpu = cpu_model;
        lora_cpu
            .inject_lora(&coeus_nn::LoraConfig::default(), 77)
            .unwrap();
        let adapter_path = dir.join("adapter.safetensors");
        lora_cpu.save_trainable_safetensors(&adapter_path).unwrap();

        let run_ad = std::process::Command::new(env!("CARGO_BIN_EXE_coeus-llm"))
            .args([
                "generate",
                "--model-dir",
                dir.to_str().unwrap(),
                "--adapter",
                adapter_path.to_str().unwrap(),
                "--prompt",
                "hi",
                "--max-new-tokens",
                "2",
                "--temperature",
                "0.0",
                "--dtype",
                "f16",
                "--device",
                "metal",
            ])
            .output()
            .unwrap();
        assert!(
            run_ad.status.success(),
            "CLI --adapter --dtype f16 generate failed: stderr={}",
            String::from_utf8_lossy(&run_ad.stderr)
        );
        let run_ad_out = String::from_utf8_lossy(&run_ad.stdout);
        assert!(
            run_ad_out.contains("device=metal") && run_ad_out.contains("dtype=f16"),
            "unexpected CLI adapter f16 output: {run_ad_out}"
        );

        let merged_guard = TempDirGuard::create("cli_merged_f16");
        let merge_cmd = std::process::Command::new(env!("CARGO_BIN_EXE_coeus-llm"))
            .args([
                "merge-adapter",
                "--model-dir",
                dir.to_str().unwrap(),
                "--adapter",
                adapter_path.to_str().unwrap(),
                "--output-dir",
                merged_guard.0.to_str().unwrap(),
                "--dtype",
                "f16",
            ])
            .output()
            .unwrap();
        assert!(
            merge_cmd.status.success(),
            "CLI merge-adapter failed: stderr={}",
            String::from_utf8_lossy(&merge_cmd.stderr)
        );
        assert!(merged_guard.0.join("model.safetensors").exists());
        assert!(merged_guard.0.join("config.json").exists());
        assert!(merged_guard.0.join("tokenizer.json").exists());

        let run_merged = std::process::Command::new(env!("CARGO_BIN_EXE_coeus-llm"))
            .args([
                "generate",
                "--model-dir",
                merged_guard.0.to_str().unwrap(),
                "--prompt",
                "hi",
                "--max-new-tokens",
                "2",
                "--temperature",
                "0.0",
                "--dtype",
                "f16",
                "--device",
                "metal",
            ])
            .output()
            .unwrap();
        assert!(
            run_merged.status.success(),
            "CLI generate from merged f16 checkpoint failed: stderr={}",
            String::from_utf8_lossy(&run_merged.stderr)
        );
    }
}

#[test]
fn metal_gla_and_gdn_chunkwise_match_recurrent_and_gdn_backward_works() {
    use coeus_autograd::Var;
    use coeus_nn::{GatedDeltaNet, GatedLinearAttention, RecurrentState};

    let metal = MetalBackend::default();
    let x_data: Vec<f32> = (0..2 * 19 * 16)
        .map(|i| (((i * 29 + 7) % 83) as f32 - 41.0) * 0.03)
        .collect();
    let x_g = Var::new(
        Tensor::from_slice_on([2, 19, 16], &x_data, &metal).unwrap(),
        false,
    )
    .unwrap();

    // 1. Live Metal GLA chunkwise vs recurrent parity.
    let gla = GatedLinearAttention::<f32, MetalBackend>::new(16, 2, 4, 4, 8, 1e-6, 101).unwrap();
    let mut gla_rec_st = RecurrentState::new();
    let mut gla_chk_st = RecurrentState::new();
    let gla_rec = gla.forward_recurrent(&x_g, Some(&mut gla_rec_st)).unwrap();
    let gla_chk = gla.forward_chunkwise(&x_g, Some(&mut gla_chk_st)).unwrap();
    assert_slice_close_f32(
        &gla_chk.tensor.to_vec().unwrap(),
        &gla_rec.tensor.to_vec().unwrap(),
        1e-4,
        "metal_gla_chunkwise_vs_recurrent_output",
    );
    assert_slice_close_f32(
        &gla_chk_st.state.as_ref().unwrap().to_vec().unwrap(),
        &gla_rec_st.state.as_ref().unwrap().to_vec().unwrap(),
        1e-4,
        "metal_gla_chunkwise_vs_recurrent_state",
    );

    // 2. Live Metal GDN chunkwise vs recurrent parity.
    let gdn = GatedDeltaNet::<f32, MetalBackend>::new(16, 2, 4, 4, 8, 1e-6, 202).unwrap();
    let mut gdn_rec_st = RecurrentState::new();
    let mut gdn_chk_st = RecurrentState::new();
    let gdn_rec = gdn.forward_recurrent(&x_g, Some(&mut gdn_rec_st)).unwrap();
    let gdn_chk = gdn.forward_chunkwise(&x_g, Some(&mut gdn_chk_st)).unwrap();
    assert_slice_close_f32(
        &gdn_chk.tensor.to_vec().unwrap(),
        &gdn_rec.tensor.to_vec().unwrap(),
        1e-4,
        "metal_gdn_chunkwise_vs_recurrent_output",
    );
    assert_slice_close_f32(
        &gdn_chk_st.state.as_ref().unwrap().to_vec().unwrap(),
        &gdn_rec_st.state.as_ref().unwrap().to_vec().unwrap(),
        1e-4,
        "metal_gdn_chunkwise_vs_recurrent_state",
    );

    // 3. Live Metal GDN chunkwise backward produces finite non-zero gradients matching CPU.
    let x_bwd = Var::new(
        Tensor::from_slice_on([1, 10, 16], &x_data[..160], &metal).unwrap(),
        true,
    )
    .unwrap();
    let y_bwd = gdn.forward_chunkwise(&x_bwd, None).unwrap();
    let loss = coeus_autograd::sum(&y_bwd).unwrap();
    loss.backward().unwrap();
    let grad_host = x_bwd.grad().unwrap().to_vec().unwrap();
    assert!(grad_host.iter().all(|v| v.is_finite()));
    let max_abs = grad_host.iter().fold(0.0_f32, |a, &b| a.max(b.abs()));
    assert!(max_abs > 1e-5, "expected non-zero GDN grad on Metal");
}

#[test]
fn metal_hybrid_3_to_1_forward_and_hidden_distill_smoke() {
    use coeus_llm::distill::hidden::{
        compute_hidden_distill_loss, HiddenDistillKind, HiddenDistillProjectors,
    };
    use coeus_llm::{HybridCausalLm, HybridConfig, LayerKind};

    let cfg = HybridConfig::three_to_one(64, 32, 64, 1, 4, 2, 8);
    assert_eq!(
        cfg.layer_kinds,
        vec![
            LayerKind::GatedDeltaNet,
            LayerKind::GatedDeltaNet,
            LayerKind::GatedDeltaNet,
            LayerKind::FullAttention,
        ]
    );
    let metal = MetalBackend::default();
    let model = HybridCausalLm::<f32, MetalBackend>::new(cfg, 333).unwrap();
    let mut states = model.new_layer_states();
    let ids = Tensor::from_slice_on(
        [1, 12],
        &[1_u32, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
        &metal,
    )
    .unwrap();

    // Short `states` slice must return ShapeMismatch (no panic).
    assert!(model
        .forward_hidden_with_taps(&ids, 0, Some(&mut states[..2]), &[1, 3])
        .is_err());

    let (hidden, taps) = model
        .forward_hidden_with_taps(&ids, 0, Some(&mut states), &[1, 3])
        .unwrap();
    assert_eq!(hidden.tensor.shape(), &[1, 12, 32]);
    assert_eq!(taps.len(), 2);

    // 2nd decode step advances recurrent & KV states cleanly.
    let next_id = Tensor::from_slice_on([1, 1], &[13_u32], &metal).unwrap();
    let (h2, _) = model
        .forward_hidden_with_taps(&next_id, 12, Some(&mut states), &[])
        .unwrap();
    assert_eq!(h2.tensor.shape(), &[1, 1, 32]);
    assert!(h2.tensor.to_vec().unwrap().iter().all(|v| v.is_finite()));

    // Non-self hidden-state distillation yields finite non-zero gradients.
    let teacher_taps: Vec<Tensor<f32, MetalBackend>> = taps
        .iter()
        .enumerate()
        .map(|(idx, t)| {
            let mut vals = t.tensor.to_vec().unwrap();
            for (k, v) in vals.iter_mut().enumerate() {
                *v += ((idx + k) % 5) as f32 * 0.25 + 0.1;
            }
            Tensor::from_slice_on(t.tensor.shape_cloned(), &vals, &metal).unwrap()
        })
        .collect();
    let mask = vec![true; 12];
    let proj = HiddenDistillProjectors::<f32, MetalBackend>::new(2, 32, 32, 7).unwrap();
    let h_loss = compute_hidden_distill_loss(
        &taps,
        &teacher_taps,
        &mask,
        &proj,
        HiddenDistillKind::Cosine,
        1e-6,
    )
    .unwrap();
    let val = h_loss.tensor.to_vec().unwrap()[0];
    assert!(val.is_finite() && val > 1e-4, "non-self distill loss={val}");
    h_loss.backward().unwrap();
    let emb_grad = model.embed_tokens.weight.grad().unwrap().to_vec().unwrap();
    assert!(emb_grad.iter().all(|v| v.is_finite()));
    let max_grad = emb_grad.iter().fold(0.0_f32, |a, &b| a.max(b.abs()));
    assert!(max_grad > 1e-6, "expected non-zero grad on hybrid model");

    // Verify named_parameters / load_named_parameters round-trip.
    let named = model.named_parameters();
    let mut model2 = model.clone();
    model2.load_named_parameters(&named).unwrap();
}

#[test]
fn metal_causal_lm_cache_relative_rope_decodes_past_max_pos() {
    let mut cfg = CausalLmConfig::tiny_scratch(64);
    cfg.bos_token_id = None;
    cfg.eos_token_id = None;
    cfg.eos_token_ids.clear();
    cfg.pad_token_id = None;
    cfg.num_hidden_layers = 1;
    cfg.hidden_size = 16;
    cfg.intermediate_size = 32;
    cfg.num_attention_heads = 4;
    cfg.num_key_value_heads = 2;
    cfg.head_dim = 4;
    cfg.max_position_embeddings = 16;
    cfg.sliding_window = Some(6);
    cfg.num_sink_tokens = 2;
    cfg.cache_relative_rope = true;
    cfg.validate().unwrap();

    let model = CausalLm::<f32, MetalBackend>::new(cfg, 811).unwrap();
    let mut caches = model.new_kv_caches();
    assert!(caches[0].is_cache_relative_rope());

    let _no_grad = coeus_autograd::no_grad_guard();
    // Run 28 tokens strictly past max_position_embeddings = 16 without ShapeMismatch.
    for pos in 0..28usize {
        let tok = (pos * 3 + 1) % 64;
        let logits = model
            .forward_logits_single_token(tok, pos, Some(&mut caches))
            .unwrap();
        assert!(logits
            .tensor
            .to_vec()
            .unwrap()
            .iter()
            .all(|v| v.is_finite()));
        assert_eq!(caches[0].total_seen(), pos + 1);
        assert!(caches[0].seq_len() <= 8);
    }
}

#[test]
fn metal_gdn_chunk32_collinear_high_beta_matches_recurrent() {
    use coeus_autograd::Var;
    use coeus_nn::{GatedDeltaNet, RecurrentState};

    let metal = MetalBackend::default();
    let seq = 32usize;
    let d_model = 8usize;
    let n_heads = 2usize;
    let d_k = 4usize;
    let d_v = 4usize;
    let mut gdn =
        GatedDeltaNet::<f32, MetalBackend>::new(d_model, n_heads, d_k, d_v, 32, 1e-6, 91).unwrap();
    let mut k_w = vec![0.0_f32; (n_heads * d_k) * d_model];
    for h in 0..n_heads {
        k_w[(h * d_k) * d_model] = 10.0;
    }
    gdn.k_proj.weight = Var::new(
        Tensor::from_slice_on([n_heads * d_k, d_model], &k_w, &metal).unwrap(),
        false,
    )
    .unwrap();
    gdn.a_proj.weight =
        Var::new(Tensor::zeros_on([n_heads, d_model], &metal).unwrap(), false).unwrap();
    gdn.a_proj.bias =
        Some(Var::new(Tensor::full_on([n_heads], -4.0_f32, &metal).unwrap(), false).unwrap());
    gdn.b_proj.weight =
        Var::new(Tensor::zeros_on([n_heads, d_model], &metal).unwrap(), false).unwrap();
    gdn.b_proj.bias =
        Some(Var::new(Tensor::full_on([n_heads], 4.6_f32, &metal).unwrap(), false).unwrap());
    let mut x_data = vec![0.0_f32; seq * d_model];
    for t in 0..seq {
        x_data[t * d_model] = 1.0;
        for d in 1..d_model {
            x_data[t * d_model + d] = (((t * 11 + d * 7) % 17) as f32 - 8.0) * 0.05;
        }
    }
    let x = Var::new(
        Tensor::from_slice_on([1, seq, d_model], &x_data, &metal).unwrap(),
        false,
    )
    .unwrap();
    let mut sr = RecurrentState::new();
    let mut sc = RecurrentState::new();
    let y_rec = gdn.forward_recurrent(&x, Some(&mut sr)).unwrap();
    let y_chk = gdn.forward_chunkwise(&x, Some(&mut sc)).unwrap();
    assert_slice_close_f32(
        &y_chk.tensor.to_vec().unwrap(),
        &y_rec.tensor.to_vec().unwrap(),
        1e-4,
        "metal_gdn_c32_collinear_high_beta",
    );
}

#[test]
fn metal_cached_gqa_scale_and_dora_scoped_cache_parity() {
    use coeus_autograd::Var;
    use coeus_nn::{GroupedQueryAttention, Linear, LoraLinear, Module, RotaryEmbedding};

    let metal = MetalBackend::default();
    // 1. Cached GQA scale_t / one_t / repeat_zeros_tensor produce exact outputs on Metal.
    let gqa = GroupedQueryAttention::<f32, MetalBackend>::new(16, 4, 2, 4, false, true, 1e-6, 51)
        .unwrap();
    let rope = RotaryEmbedding::<f32, MetalBackend>::new(32, 4, 10_000.0).unwrap();
    let x_g = Var::new(
        Tensor::from_slice_on(
            [1, 6, 16],
            &(0..96).map(|i| (i as f32) * 0.02 - 0.5).collect::<Vec<_>>(),
            &metal,
        )
        .unwrap(),
        false,
    )
    .unwrap();
    let y_g = gqa
        .forward_with_rope_and_cache(&x_g, &rope, 0, None)
        .unwrap();
    assert_eq!(y_g.tensor.shape(), &[1, 6, 16]);
    assert!(y_g.tensor.to_vec().unwrap().iter().all(|v| v.is_finite()));

    // 2. Scoped DoRA denom cache matches uncached output bit-close on Metal.
    let base = Linear::<f32, MetalBackend>::with_seed(16, 12, false, 61).unwrap();
    let mut dora = LoraLinear::from_linear_with_dora(base, 4, 8.0, 0.0, true, 67).unwrap();
    let b_vals: Vec<f32> = (0..48).map(|i| (i as f32) * 0.01 - 0.2).collect();
    dora.lora_b = Var::new(
        Tensor::from_slice_on([12, 4], &b_vals, &metal).unwrap(),
        false,
    )
    .unwrap();

    let x_d = Var::new(
        Tensor::from_slice_on(
            [3, 16],
            &(0..48).map(|i| (i as f32) * 0.03 - 0.7).collect::<Vec<_>>(),
            &metal,
        )
        .unwrap(),
        false,
    )
    .unwrap();
    let y_uncached = dora.forward(&x_d).unwrap().tensor.to_vec().unwrap();
    dora.begin_dora_cache();
    let y_cached1 = dora.forward(&x_d).unwrap().tensor.to_vec().unwrap();
    let y_cached2 = dora.forward(&x_d).unwrap().tensor.to_vec().unwrap();
    dora.end_dora_cache();

    assert_slice_close_f32(&y_cached1, &y_uncached, 1e-6, "metal_dora_cache_pass1");
    assert_slice_close_f32(&y_cached2, &y_uncached, 1e-6, "metal_dora_cache_pass2");
}

#[test]
fn metal_flash_decode_parity_f32_and_f16() {
    use coeus_autograd::Var;
    use coeus_nn::{GroupedQueryAttention, KvCache, KvCachePolicy, RotaryEmbedding, SinkRopeMode};
    use coeus_ops::{ElementwiseOps, FlashDecodeParams};
    use eunomia::F16;

    let _no_grad = coeus_autograd::no_grad_guard();
    let cpu = MoiraiBackend::new();
    let metal = MetalBackend::default();
    let has_f16 = metal_supports_f16().unwrap();

    let batch = 1usize;
    let d_model = 16usize;
    let n_heads = 4usize;
    let n_kv = 2usize;
    let d_head = 4usize;

    let gqa_cpu = GroupedQueryAttention::<f32, MoiraiBackend>::new(
        d_model, n_heads, n_kv, d_head, false, true, 1e-6, 131,
    )
    .unwrap();
    let gqa_gpu = GroupedQueryAttention::<f32, MetalBackend>::new(
        d_model, n_heads, n_kv, d_head, false, true, 1e-6, 131,
    )
    .unwrap();
    let rope_cpu = RotaryEmbedding::<f32, MoiraiBackend>::new(1024, d_head, 10_000.0).unwrap();
    let rope_gpu = RotaryEmbedding::<f32, MetalBackend>::new(1024, d_head, 10_000.0).unwrap();

    // Verify exact parity for both Full and SlidingWindow+Sink across seq_k = 17, 64, 600.
    for (policy, tag) in [
        (KvCachePolicy::Full, "full"),
        (
            KvCachePolicy::SlidingWindow {
                window_size: 512,
                num_sink_tokens: 4,
                rope_mode: SinkRopeMode::Absolute,
            },
            "swa_sink",
        ),
    ] {
        for &seq_k in &[17usize, 64, 600] {
            let prompt_len = seq_k - 1;
            let prompt_data: Vec<f32> = (0..(batch * prompt_len * d_model))
                .map(|i| (((i * 17 + 3) % 41) as f32 - 20.0) * 0.025)
                .collect();
            let tok_data: Vec<f32> = (0..(batch * d_model))
                .map(|i| (((i * 13 + seq_k) % 29) as f32 - 14.0) * 0.03)
                .collect();

            let x_p_cpu = Var::new(
                Tensor::from_slice_on([batch, prompt_len, d_model], &prompt_data, &cpu).unwrap(),
                false,
            )
            .unwrap();
            let x_p_gpu = Var::new(
                Tensor::from_slice_on([batch, prompt_len, d_model], &prompt_data, &metal).unwrap(),
                false,
            )
            .unwrap();
            let x_t_cpu = Var::new(
                Tensor::from_slice_on([batch, 1, d_model], &tok_data, &cpu).unwrap(),
                false,
            )
            .unwrap();
            let x_t_gpu = Var::new(
                Tensor::from_slice_on([batch, 1, d_model], &tok_data, &metal).unwrap(),
                false,
            )
            .unwrap();

            let mut cache_cpu = KvCache::with_policy(policy);
            let mut cache_gpu = KvCache::with_policy(policy);
            let _ = gqa_cpu
                .forward_with_rope_and_cache(&x_p_cpu, &rope_cpu, 0, Some(&mut cache_cpu))
                .unwrap();
            let _ = gqa_gpu
                .forward_with_rope_and_cache(&x_p_gpu, &rope_gpu, 0, Some(&mut cache_gpu))
                .unwrap();

            let y_cpu = gqa_cpu
                .forward_with_rope_and_cache(&x_t_cpu, &rope_cpu, prompt_len, Some(&mut cache_cpu))
                .unwrap();
            let y_gpu = gqa_gpu
                .forward_with_rope_and_cache(&x_t_gpu, &rope_gpu, prompt_len, Some(&mut cache_gpu))
                .unwrap();
            assert_slice_close_f32(
                &y_gpu.tensor.to_vec().unwrap(),
                y_cpu.tensor.as_slice(),
                2e-4,
                &format!("metal_flash_decode_f32_{tag}_k{seq_k}"),
            );
        }
    }

    // Direct `try_flash_decode_storage` check with explicit SlidingWindow + Sink masking.
    let kv_len = 64usize;
    let window_size = 16usize;
    let num_sink = 4usize;
    let q_data: Vec<f32> = (0..(batch * n_heads * d_head))
        .map(|i| (((i * 7 + 5) % 19) as f32 - 9.0) * 0.1)
        .collect();
    let k_data: Vec<f32> = (0..(batch * n_kv * kv_len * d_head))
        .map(|i| (((i * 11 + 2) % 31) as f32 - 15.0) * 0.08)
        .collect();
    let v_data: Vec<f32> = (0..(batch * n_kv * kv_len * d_head))
        .map(|i| (((i * 5 + 1) % 23) as f32 - 11.0) * 0.09)
        .collect();
    let scale = (1.0_f64 / (d_head as f64).sqrt()) as f32;

    let mut ref_out = vec![0.0_f32; q_data.len()];
    let n_rep = n_heads / n_kv;
    let recent_start = kv_len.saturating_sub(window_size);
    for h_q in 0..n_heads {
        let h_kv = h_q / n_rep;
        let q_off = h_q * d_head;
        let mut max_s = f32::NEG_INFINITY;
        let mut scores = Vec::with_capacity(num_sink + window_size);
        let mut vals = Vec::with_capacity(num_sink + window_size);
        for t in 0..kv_len {
            if t >= num_sink && t < recent_start {
                continue;
            }
            let kv_off = (h_kv * kv_len + t) * d_head;
            let mut dot = 0.0_f32;
            for d in 0..d_head {
                dot += q_data[q_off + d] * k_data[kv_off + d];
            }
            let s = dot * scale;
            if s > max_s {
                max_s = s;
            }
            scores.push(s);
            vals.push(kv_off);
        }
        let mut denom = 0.0_f32;
        for &s in &scores {
            denom += (s - max_s).exp();
        }
        for d in 0..d_head {
            let mut acc = 0.0_f32;
            for (&s, &kv_off) in scores.iter().zip(vals.iter()) {
                acc += ((s - max_s).exp() / denom) * v_data[kv_off + d];
            }
            ref_out[q_off + d] = acc;
        }
    }

    let q_gpu = Tensor::from_slice_on([batch, n_heads, 1, d_head], &q_data, &metal).unwrap();
    let k_gpu = Tensor::from_slice_on([batch, n_kv, kv_len, d_head], &k_data, &metal).unwrap();
    let v_gpu = Tensor::from_slice_on([batch, n_kv, kv_len, d_head], &v_data, &metal).unwrap();
    let params = FlashDecodeParams {
        batch,
        n_q: n_heads,
        n_kv,
        d_head,
        kv_stride: kv_len,
        kv_len,
        scale,
        window_size: Some(window_size),
        num_sink_tokens: num_sink,
    };
    let out_buf = metal
        .try_flash_decode_storage(q_gpu.storage(), k_gpu.storage(), v_gpu.storage(), params)
        .expect("MetalBackend must expose fused flash_decode_into")
        .unwrap();
    let out_t = Tensor::<f32, MetalBackend>::from_raw_parts(
        out_buf,
        coeus_core::Layout::new([batch, n_heads, 1, d_head].into()),
    );
    assert_slice_close_f32(
        &out_t.to_vec().unwrap(),
        &ref_out,
        1e-4,
        "metal_flash_decode_direct_swa_sink_f32",
    );

    if has_f16 {
        let q_f16: Vec<F16> = q_data
            .iter()
            .map(|&v| F16::from_f64(f64::from(v)))
            .collect();
        let k_f16: Vec<F16> = k_data
            .iter()
            .map(|&v| F16::from_f64(f64::from(v)))
            .collect();
        let v_f16: Vec<F16> = v_data
            .iter()
            .map(|&v| F16::from_f64(f64::from(v)))
            .collect();
        let q_g16 = Tensor::from_slice_on([batch, n_heads, 1, d_head], &q_f16, &metal).unwrap();
        let k_g16 = Tensor::from_slice_on([batch, n_kv, kv_len, d_head], &k_f16, &metal).unwrap();
        let v_g16 = Tensor::from_slice_on([batch, n_kv, kv_len, d_head], &v_f16, &metal).unwrap();
        let out_b16 = metal
            .try_flash_decode_storage(q_g16.storage(), k_g16.storage(), v_g16.storage(), params)
            .expect("MetalBackend must expose fused F16 flash_decode_into")
            .unwrap();
        let out_t16 = Tensor::<F16, MetalBackend>::from_raw_parts(
            out_b16,
            coeus_core::Layout::new([batch, n_heads, 1, d_head].into()),
        );
        let got_f32: Vec<f32> = out_t16
            .to_vec()
            .unwrap()
            .into_iter()
            .map(|v| v.to_f64() as f32)
            .collect();
        assert_slice_close_f32(
            &got_f32,
            &ref_out,
            1e-2,
            "metal_flash_decode_direct_swa_sink_f16",
        );

        let gqa_f16 = GroupedQueryAttention::<F16, MetalBackend>::from_parts_general(
            coeus_nn::Linear {
                weight: Var::new(
                    Tensor::from_slice_on(
                        [n_heads * d_head, d_model],
                        &gqa_gpu
                            .q_proj
                            .weight
                            .tensor
                            .to_vec()
                            .unwrap()
                            .into_iter()
                            .map(|v| F16::from_f64(f64::from(v)))
                            .collect::<Vec<_>>(),
                        &metal,
                    )
                    .unwrap(),
                    false,
                )
                .unwrap(),
                bias: None,
            },
            coeus_nn::Linear {
                weight: Var::new(
                    Tensor::from_slice_on(
                        [n_kv * d_head, d_model],
                        &gqa_gpu
                            .k_proj
                            .weight
                            .tensor
                            .to_vec()
                            .unwrap()
                            .into_iter()
                            .map(|v| F16::from_f64(f64::from(v)))
                            .collect::<Vec<_>>(),
                        &metal,
                    )
                    .unwrap(),
                    false,
                )
                .unwrap(),
                bias: None,
            },
            coeus_nn::Linear {
                weight: Var::new(
                    Tensor::from_slice_on(
                        [n_kv * d_head, d_model],
                        &gqa_gpu
                            .v_proj
                            .weight
                            .tensor
                            .to_vec()
                            .unwrap()
                            .into_iter()
                            .map(|v| F16::from_f64(f64::from(v)))
                            .collect::<Vec<_>>(),
                        &metal,
                    )
                    .unwrap(),
                    false,
                )
                .unwrap(),
                bias: None,
            },
            coeus_nn::Linear {
                weight: Var::new(
                    Tensor::from_slice_on(
                        [d_model, n_heads * d_head],
                        &gqa_gpu
                            .o_proj
                            .weight
                            .tensor
                            .to_vec()
                            .unwrap()
                            .into_iter()
                            .map(|v| F16::from_f64(f64::from(v)))
                            .collect::<Vec<_>>(),
                        &metal,
                    )
                    .unwrap(),
                    false,
                )
                .unwrap(),
                bias: None,
            },
            None,
            None,
            d_model,
            n_heads,
            n_kv,
            d_head,
        )
        .unwrap();
        let gqa_cpu_no_qk = GroupedQueryAttention::<f32, MoiraiBackend>::from_parts_general(
            coeus_nn::Linear {
                weight: gqa_cpu.q_proj.weight.clone(),
                bias: None,
            },
            coeus_nn::Linear {
                weight: gqa_cpu.k_proj.weight.clone(),
                bias: None,
            },
            coeus_nn::Linear {
                weight: gqa_cpu.v_proj.weight.clone(),
                bias: None,
            },
            coeus_nn::Linear {
                weight: gqa_cpu.o_proj.weight.clone(),
                bias: None,
            },
            None,
            None,
            d_model,
            n_heads,
            n_kv,
            d_head,
        )
        .unwrap();
        let rope_f16 = RotaryEmbedding::<F16, MetalBackend>::new(1024, d_head, 10_000.0).unwrap();
        for &seq_k in &[17usize, 64, 600] {
            let prompt_len = seq_k - 1;
            let prompt_data: Vec<f32> = (0..(batch * prompt_len * d_model))
                .map(|i| (((i * 19 + 7) % 37) as f32 - 18.0) * 0.02)
                .collect();
            let tok_data: Vec<f32> = (0..(batch * d_model))
                .map(|i| (((i * 11 + seq_k) % 29) as f32 - 14.0) * 0.025)
                .collect();
            let xp_f16: Vec<F16> = prompt_data
                .iter()
                .map(|&v| F16::from_f64(f64::from(v)))
                .collect();
            let xt_f16: Vec<F16> = tok_data
                .iter()
                .map(|&v| F16::from_f64(f64::from(v)))
                .collect();

            let mut cc = KvCache::with_policy(KvCachePolicy::Full);
            let mut cg = KvCache::with_policy(KvCachePolicy::Full);
            let _ = gqa_cpu_no_qk
                .forward_with_rope_cache_and_mask_dispatched(
                    &Var::new(
                        Tensor::from_slice_on([batch, prompt_len, d_model], &prompt_data, &cpu)
                            .unwrap(),
                        false,
                    )
                    .unwrap(),
                    &rope_cpu,
                    0,
                    Some(&mut cc),
                    None,
                )
                .unwrap();
            let _ = gqa_f16
                .forward_with_rope_cache_and_mask_dispatched(
                    &Var::new(
                        Tensor::from_slice_on([batch, prompt_len, d_model], &xp_f16, &metal)
                            .unwrap(),
                        false,
                    )
                    .unwrap(),
                    &rope_f16,
                    0,
                    Some(&mut cg),
                    None,
                )
                .unwrap();
            let yc = gqa_cpu_no_qk
                .forward_with_rope_cache_and_mask_dispatched(
                    &Var::new(
                        Tensor::from_slice_on([batch, 1, d_model], &tok_data, &cpu).unwrap(),
                        false,
                    )
                    .unwrap(),
                    &rope_cpu,
                    prompt_len,
                    Some(&mut cc),
                    None,
                )
                .unwrap();
            let yg = gqa_f16
                .forward_with_rope_cache_and_mask_dispatched(
                    &Var::new(
                        Tensor::from_slice_on([batch, 1, d_model], &xt_f16, &metal).unwrap(),
                        false,
                    )
                    .unwrap(),
                    &rope_f16,
                    prompt_len,
                    Some(&mut cg),
                    None,
                )
                .unwrap();
            let yg_f32: Vec<f32> = yg
                .tensor
                .to_vec()
                .unwrap()
                .into_iter()
                .map(|v| v.to_f64() as f32)
                .collect();
            assert_slice_close_f32(
                &yg_f32,
                yc.tensor.as_slice(),
                2e-2,
                &format!("metal_flash_decode_gqa_f16_k{seq_k}"),
            );
        }

        // Explicit F16 Split-K (`kv_len = 600`, `window_size = 550`, `num_sink_tokens = 4`
        // -> `554 > 512` visible tokens) parity check against exact f64 reference.
        let sk_len = 600usize;
        let sk_window = 550usize;
        let sk_sink = 4usize;
        let sk_k_data: Vec<f32> = (0..(batch * n_kv * sk_len * d_head))
            .map(|i| (((i * 13 + 7) % 37) as f32 - 18.0) * 0.05)
            .collect();
        let sk_v_data: Vec<f32> = (0..(batch * n_kv * sk_len * d_head))
            .map(|i| (((i * 17 + 3) % 29) as f32 - 14.0) * 0.06)
            .collect();
        let mut sk_ref = vec![0.0_f32; q_data.len()];
        let sk_recent_start = sk_len.saturating_sub(sk_window);
        for h_q in 0..n_heads {
            let h_kv = h_q / n_rep;
            let q_off = h_q * d_head;
            let mut max_s = f64::NEG_INFINITY;
            let mut scores = Vec::with_capacity(sk_sink + sk_window);
            let mut vals = Vec::with_capacity(sk_sink + sk_window);
            for t in 0..sk_len {
                if t >= sk_sink && t < sk_recent_start {
                    continue;
                }
                let kv_off = (h_kv * sk_len + t) * d_head;
                let mut dot = 0.0_f64;
                for d in 0..d_head {
                    dot += f64::from(q_data[q_off + d]) * f64::from(sk_k_data[kv_off + d]);
                }
                let s = dot * f64::from(scale);
                if s > max_s {
                    max_s = s;
                }
                scores.push(s);
                vals.push(kv_off);
            }
            let denom: f64 = scores.iter().map(|&s| (s - max_s).exp()).sum();
            for d in 0..d_head {
                let mut acc = 0.0_f64;
                for (&s, &kv_off) in scores.iter().zip(vals.iter()) {
                    acc += ((s - max_s).exp() / denom) * f64::from(sk_v_data[kv_off + d]);
                }
                sk_ref[q_off + d] = acc as f32;
            }
        }
        let sk_k_f16: Vec<F16> = sk_k_data
            .iter()
            .map(|&v| F16::from_f64(f64::from(v)))
            .collect();
        let sk_v_f16: Vec<F16> = sk_v_data
            .iter()
            .map(|&v| F16::from_f64(f64::from(v)))
            .collect();
        let sk_k_g16 =
            Tensor::from_slice_on([batch, n_kv, sk_len, d_head], &sk_k_f16, &metal).unwrap();
        let sk_v_g16 =
            Tensor::from_slice_on([batch, n_kv, sk_len, d_head], &sk_v_f16, &metal).unwrap();
        let sk_params = FlashDecodeParams {
            batch,
            n_q: n_heads,
            n_kv,
            d_head,
            kv_stride: sk_len,
            kv_len: sk_len,
            scale,
            window_size: Some(sk_window),
            num_sink_tokens: sk_sink,
        };
        let sk_out_buf = metal
            .try_flash_decode_storage(
                q_g16.storage(),
                sk_k_g16.storage(),
                sk_v_g16.storage(),
                sk_params,
            )
            .expect("MetalBackend must expose fused F16 Split-K flash_decode_into")
            .unwrap();
        let sk_out_t = Tensor::<F16, MetalBackend>::from_raw_parts(
            sk_out_buf,
            coeus_core::Layout::new([batch, n_heads, 1, d_head].into()),
        );
        let sk_got: Vec<f32> = sk_out_t
            .to_vec()
            .unwrap()
            .into_iter()
            .map(|v| v.to_f64() as f32)
            .collect();
        assert_slice_close_f32(&sk_got, &sk_ref, 2e-2, "metal_flash_decode_splitk_554_f16");
    }

    // Verify `d_head = 320` (> 256) cleanly falls back to unfused single-tier attention.
    let big_d = 320usize;
    let big_dm = 320usize;
    let big_gqa_cpu = GroupedQueryAttention::<f32, MoiraiBackend>::new(
        big_dm, 1, 1, big_d, false, true, 1e-6, 173,
    )
    .unwrap();
    let big_gqa_gpu = GroupedQueryAttention::<f32, MetalBackend>::new(
        big_dm, 1, 1, big_d, false, true, 1e-6, 173,
    )
    .unwrap();
    let big_rope_cpu = RotaryEmbedding::<f32, MoiraiBackend>::new(16, big_d, 10_000.0).unwrap();
    let big_rope_gpu = RotaryEmbedding::<f32, MetalBackend>::new(16, big_d, 10_000.0).unwrap();
    let big_p_data: Vec<f32> = (0..(4 * big_dm))
        .map(|i| (((i * 7 + 1) % 31) as f32 - 15.0) * 0.01)
        .collect();
    let big_t_data: Vec<f32> = (0..big_dm)
        .map(|i| (((i * 11 + 3) % 29) as f32 - 14.0) * 0.01)
        .collect();
    let mut big_cc = KvCache::new();
    let mut big_cg = KvCache::new();
    let _ = big_gqa_cpu
        .forward_with_rope_and_cache(
            &Var::new(
                Tensor::from_slice_on([1, 4, big_dm], &big_p_data, &cpu).unwrap(),
                false,
            )
            .unwrap(),
            &big_rope_cpu,
            0,
            Some(&mut big_cc),
        )
        .unwrap();
    let _ = big_gqa_gpu
        .forward_with_rope_and_cache(
            &Var::new(
                Tensor::from_slice_on([1, 4, big_dm], &big_p_data, &metal).unwrap(),
                false,
            )
            .unwrap(),
            &big_rope_gpu,
            0,
            Some(&mut big_cg),
        )
        .unwrap();
    let big_yc = big_gqa_cpu
        .forward_with_rope_and_cache(
            &Var::new(
                Tensor::from_slice_on([1, 1, big_dm], &big_t_data, &cpu).unwrap(),
                false,
            )
            .unwrap(),
            &big_rope_cpu,
            4,
            Some(&mut big_cc),
        )
        .unwrap();
    let big_yg = big_gqa_gpu
        .forward_with_rope_and_cache(
            &Var::new(
                Tensor::from_slice_on([1, 1, big_dm], &big_t_data, &metal).unwrap(),
                false,
            )
            .unwrap(),
            &big_rope_gpu,
            4,
            Some(&mut big_cg),
        )
        .unwrap();
    assert_slice_close_f32(
        &big_yg.tensor.to_vec().unwrap(),
        big_yc.tensor.as_slice(),
        2e-4,
        "metal_flash_decode_fallback_dhead_320",
    );
}

#[test]
fn metal_layer0_rms_norm_offset_fast_path() {
    use coeus_autograd::Var;
    use coeus_core::Storage;
    use coeus_nn::{Module, RMSNorm};
    use eunomia::F16;

    let _no_grad = coeus_autograd::no_grad_guard();
    let cpu = MoiraiBackend::new();
    let metal = MetalBackend::default();
    let has_f16 = metal_supports_f16().unwrap();

    let rows = 8usize;
    let hidden = 16usize;
    let table_data: Vec<f32> = (0..(rows * hidden))
        .map(|i| (((i * 23 + 7) % 53) as f32 - 26.0) * 0.05)
        .collect();
    let w_data: Vec<f32> = (0..hidden).map(|i| 0.5 + (i as f32) * 0.07).collect();

    let table_cpu = Tensor::from_slice_on([rows, hidden], &table_data, &cpu).unwrap();
    let table_gpu = Tensor::from_slice_on([rows, hidden], &table_data, &metal).unwrap();

    let norm_cpu = RMSNorm::<f32, MoiraiBackend>::from_parts(
        Var::new(
            Tensor::from_slice_on([hidden], &w_data, &cpu).unwrap(),
            false,
        )
        .unwrap(),
        1e-5,
    )
    .unwrap();
    let norm_gpu = RMSNorm::<f32, MetalBackend>::from_parts(
        Var::new(
            Tensor::from_slice_on([hidden], &w_data, &metal).unwrap(),
            false,
        )
        .unwrap(),
        1e-5,
    )
    .unwrap();

    // 1. Non-zero-offset slice mirroring Layer 0 `embed_tokens.weight` row lookup.
    let slice_cpu = table_cpu.slice(&[(3, 5), (0, hidden)]);
    let slice_gpu = table_gpu.slice(&[(3, 5), (0, hidden)]);
    assert!(slice_gpu.is_contiguous());
    assert_eq!(slice_gpu.layout().offset(), 3 * hidden);
    assert_slice_close_f32(
        &norm_gpu
            .forward(&Var::new(slice_gpu, false).unwrap())
            .unwrap()
            .tensor
            .to_vec()
            .unwrap(),
        norm_cpu
            .forward(&Var::new(slice_cpu, false).unwrap())
            .unwrap()
            .tensor
            .as_slice(),
        1e-5,
        "metal_rms_norm_offset_layer0",
    );

    // 2. Row-0 slice (`x_offset == 0`, `storage.len() > numel()`).
    let row0_cpu = table_cpu.slice(&[(0, 2), (0, hidden)]);
    let row0_gpu = table_gpu.slice(&[(0, 2), (0, hidden)]);
    assert_eq!(row0_gpu.layout().offset(), 0);
    assert!(row0_gpu.storage().len() > row0_gpu.numel());
    assert_slice_close_f32(
        &norm_gpu
            .forward(&Var::new(row0_gpu, false).unwrap())
            .unwrap()
            .tensor
            .to_vec()
            .unwrap(),
        norm_cpu
            .forward(&Var::new(row0_cpu, false).unwrap())
            .unwrap()
            .tensor
            .as_slice(),
        1e-5,
        "metal_rms_norm_offset_row0_subslice",
    );

    // 3. Non-4-aligned element offset (`offset = 3`) in f32 and F16.
    let unaligned_layout =
        coeus_core::Layout::from_shape_strides(vec![2, hidden].into(), vec![hidden, 1].into(), 3);
    let raw_cpu = Tensor::from_slice_on([rows * hidden], &table_data, &cpu).unwrap();
    let raw_gpu = Tensor::from_slice_on([rows * hidden], &table_data, &metal).unwrap();
    let un_cpu = Tensor::from_raw_parts(raw_cpu.storage().clone(), unaligned_layout.clone());
    let un_gpu = Tensor::from_raw_parts(raw_gpu.storage().clone(), unaligned_layout.clone());
    let un_ref = norm_cpu
        .forward(&Var::new(un_cpu, false).unwrap())
        .unwrap()
        .tensor
        .as_slice()
        .to_vec();
    assert_slice_close_f32(
        &norm_gpu
            .forward(&Var::new(un_gpu, false).unwrap())
            .unwrap()
            .tensor
            .to_vec()
            .unwrap(),
        &un_ref,
        1e-5,
        "metal_rms_norm_offset_unaligned3_f32",
    );

    if has_f16 {
        let t_f16: Vec<F16> = table_data
            .iter()
            .map(|&v| F16::from_f64(f64::from(v)))
            .collect();
        let w_f16: Vec<F16> = w_data
            .iter()
            .map(|&v| F16::from_f64(f64::from(v)))
            .collect();
        let raw_g16 = Tensor::from_slice_on([rows * hidden], &t_f16, &metal).unwrap();
        let un_g16 = Tensor::from_raw_parts(raw_g16.storage().clone(), unaligned_layout);
        let norm_g16 = RMSNorm::<F16, MetalBackend>::from_parts(
            Var::new(
                Tensor::from_slice_on([hidden], &w_f16, &metal).unwrap(),
                false,
            )
            .unwrap(),
            1e-5,
        )
        .unwrap();
        let got_f32: Vec<f32> = norm_g16
            .forward(&Var::new(un_g16, false).unwrap())
            .unwrap()
            .tensor
            .to_vec()
            .unwrap()
            .into_iter()
            .map(|v| v.to_f64() as f32)
            .collect();
        assert_slice_close_f32(
            &got_f32,
            &un_ref,
            1e-2,
            "metal_rms_norm_offset_unaligned3_f16",
        );
    }
}

#[test]
fn metal_clear_buffer_zero_in_batch_and_slab_pool_stats() {
    use coeus_core::ComputeBackend;
    use coeus_metal::metal_storage_pool_stats;
    use coeus_ops::BatchControlOps;

    let metal = MetalBackend::default();

    let mut dirty = Tensor::from_slice_on([4096], &vec![3.5_f32; 4096], &metal).unwrap();
    metal
        .with_batch(|b| {
            b.fill_zero(dirty.storage_mut()?)?;
            Ok(())
        })
        .unwrap();
    let cleared = dirty.to_vec().unwrap();
    assert!(
        cleared.iter().all(|&v| v == 0.0),
        "clear_buffer_zero inside with_batch must zero all elements"
    );

    // Warm one matching slab, drop it, then repeatedly allocate+drop to verify real slab hits.
    drop(dirty);
    let before = metal_storage_pool_stats().unwrap();
    for _ in 0..4 {
        let reused = Tensor::<f32, MetalBackend>::zeros_on([4096], &metal).unwrap();
        std::hint::black_box(&reused);
        drop(reused);
    }
    let after = metal_storage_pool_stats().unwrap();
    assert!(
        after.hits > before.hits,
        "expected real Metal slab pool reuse hits to increase: before={before:?}, after={after:?}"
    );
}

#[test]
fn metal_two_tier_full_swa_and_paged_sparse_flash_decode_parity() {
    use coeus_autograd::Var;
    use coeus_metal::{clear_metal_bind_group_cache, metal_bind_group_cache_stats};
    use coeus_nn::{GroupedQueryAttention, KvCache, KvCachePolicy, RotaryEmbedding, SinkRopeMode};
    use eunomia::F16;

    let _ng = coeus_autograd::no_grad_guard();
    let cpu = MoiraiBackend::new();
    let metal = MetalBackend::default();
    let batch = 1usize;
    let n_heads = 4usize;
    let n_kv = 2usize;
    let d_head = 16usize;
    let d_model = n_heads * d_head;

    let gqa_cpu = GroupedQueryAttention::<f32, MoiraiBackend>::new(
        d_model, n_heads, n_kv, d_head, false, true, 1e-6, 314,
    )
    .unwrap();
    let gqa_gpu = GroupedQueryAttention::<f32, MetalBackend>::new(
        d_model, n_heads, n_kv, d_head, false, true, 1e-6, 314,
    )
    .unwrap();
    let rope_cpu = RotaryEmbedding::<f32, MoiraiBackend>::new(1024, d_head, 10_000.0).unwrap();
    let rope_gpu = RotaryEmbedding::<f32, MetalBackend>::new(1024, d_head, 10_000.0).unwrap();

    // Helper: run prefill + decode steps and compare final token output against CPU.
    let run_policy_parity =
        |policy: KvCachePolicy, total_len: usize, decode_steps: usize, tol: f32, label: &str| {
            let prompt_len = total_len - decode_steps;
            let x_data: Vec<f32> = (0..(batch * total_len * d_model))
                .map(|i| (((i * 17 + 5) % 41) as f32 - 20.0) * 0.02)
                .collect();
            let mut cc = KvCache::with_policy(policy);
            let mut cg = KvCache::with_policy(policy);
            let _ = gqa_cpu
                .forward_with_rope_and_cache(
                    &Var::new(
                        Tensor::from_slice_on(
                            [batch, prompt_len, d_model],
                            &x_data[..batch * prompt_len * d_model],
                            &cpu,
                        )
                        .unwrap(),
                        false,
                    )
                    .unwrap(),
                    &rope_cpu,
                    0,
                    Some(&mut cc),
                )
                .unwrap();
            let _ = gqa_gpu
                .forward_with_rope_and_cache(
                    &Var::new(
                        Tensor::from_slice_on(
                            [batch, prompt_len, d_model],
                            &x_data[..batch * prompt_len * d_model],
                            &metal,
                        )
                        .unwrap(),
                        false,
                    )
                    .unwrap(),
                    &rope_gpu,
                    0,
                    Some(&mut cg),
                )
                .unwrap();
            for pos in prompt_len..total_len {
                let start = pos * d_model;
                let end = start + d_model;
                let yc = gqa_cpu
                    .forward_with_rope_and_cache(
                        &Var::new(
                            Tensor::from_slice_on([batch, 1, d_model], &x_data[start..end], &cpu)
                                .unwrap(),
                            false,
                        )
                        .unwrap(),
                        &rope_cpu,
                        pos,
                        Some(&mut cc),
                    )
                    .unwrap();
                let yg = gqa_gpu
                    .forward_with_rope_and_cache(
                        &Var::new(
                            Tensor::from_slice_on([batch, 1, d_model], &x_data[start..end], &metal)
                                .unwrap(),
                            false,
                        )
                        .unwrap(),
                        &rope_gpu,
                        pos,
                        Some(&mut cg),
                    )
                    .unwrap();
                let yg_host = yg.tensor.to_vec().unwrap();
                assert_slice_close_f32(
                    &yg_host,
                    yc.tensor.as_slice(),
                    tol,
                    &format!("{label}_pos{pos}"),
                );
            }
        };

    // 1. Full 2-tier decode across block boundaries (single-split & Split-K 2-tier).
    for &seq_k in &[65usize, 97, 130, 560] {
        run_policy_parity(
            KvCachePolicy::Full,
            seq_k,
            2,
            2e-4,
            &format!("metal_full_2tier_{seq_k}"),
        );
    }

    // 2. SlidingWindow (Absolute) across window/block boundaries & window < 64 & window == 0.
    for &(win, sink, total) in &[
        (128usize, 4usize, 200usize),
        (24, 4, 40),
        (64, 0, 65),
        (64, 0, 129),
        (0, 4, 12),
    ] {
        run_policy_parity(
            KvCachePolicy::SlidingWindow {
                window_size: win,
                num_sink_tokens: sink,
                rope_mode: SinkRopeMode::Absolute,
            },
            total,
            2,
            2e-4,
            &format!("metal_swa_w{win}_s{sink}_t{total}"),
        );
    }

    // 3. BlockSparse Quest: short-circuit (all selected) & true sparse paged-tail / paged-only.
    run_policy_parity(
        KvCachePolicy::BlockSparse {
            top_k_blocks: 0,
            num_sink_blocks: 1,
            num_recent_blocks: 1,
        },
        2 * 64 + 10,
        2,
        2e-4,
        "metal_sparse_all_selected",
    );
    // True sparse with tail_len = 17 (paged + tail two-tier kernel).
    run_policy_parity(
        KvCachePolicy::BlockSparse {
            top_k_blocks: 2,
            num_sink_blocks: 1,
            num_recent_blocks: 1,
        },
        6 * 64 + 17,
        2,
        2e-4,
        "metal_sparse_paged_tail17",
    );
    // True sparse with tail_len = 0 (paged-only kernel).
    run_policy_parity(
        KvCachePolicy::BlockSparse {
            top_k_blocks: 2,
            num_sink_blocks: 1,
            num_recent_blocks: 1,
        },
        6 * 64,
        1,
        2e-4,
        "metal_sparse_paged_tail0",
    );

    // 4. Bind-group cache telemetry: hits strictly increase across consecutive
    //    batched decode steps (which use the stable BatchUniformArena).
    use coeus_ops::BatchControlOps;
    clear_metal_bind_group_cache().unwrap();
    let mut cg = KvCache::with_policy(KvCachePolicy::Full);
    let pre_len = 70usize;
    let x_pre: Vec<f32> = (0..(batch * pre_len * d_model))
        .map(|i| ((i as f32) * 0.03).sin())
        .collect();
    let _ = gqa_gpu
        .forward_with_rope_and_cache(
            &Var::new(
                Tensor::from_slice_on([batch, pre_len, d_model], &x_pre, &metal).unwrap(),
                false,
            )
            .unwrap(),
            &rope_gpu,
            0,
            Some(&mut cg),
        )
        .unwrap();
    let before = metal_bind_group_cache_stats().unwrap();
    for step in 0..4usize {
        let tok: Vec<f32> = (0..d_model)
            .map(|i| (((i + step) as f32) * 0.07).cos())
            .collect();
        let tok_var = Var::new(
            Tensor::from_slice_on([batch, 1, d_model], &tok, &metal).unwrap(),
            false,
        )
        .unwrap();
        let _ = metal
            .with_batch(|_| {
                gqa_gpu
                    .forward_with_rope_and_cache(&tok_var, &rope_gpu, pre_len + step, Some(&mut cg))
                    .map_err(|e| match e {
                        coeus_nn::ModuleError::Backend { source, .. } => source,
                        other => panic!("unexpected module error in decode step: {other}"),
                    })
            })
            .unwrap();
    }
    let after = metal_bind_group_cache_stats().unwrap();
    assert!(
        after.hits > before.hits,
        "expected Metal bind-group cache hits to increase across batched decode steps: before={before:?}, after={after:?}"
    );

    // 5. F16 parity for Full 2-tier, SlidingWindow (Absolute), and BlockSparse paged-tail.
    if coeus_metal::metal_supports_f16().unwrap_or(false) {
        let to_f16_lin = |lin: &coeus_nn::Linear<f32, MetalBackend>| {
            let w_f32 = lin.weight.tensor.to_vec().unwrap();
            let shape = lin.weight.tensor.shape().to_vec();
            let w_f16: Vec<F16> = w_f32.iter().map(|&v| F16::from_f64(f64::from(v))).collect();
            coeus_nn::Linear {
                weight: Var::new(
                    Tensor::from_slice_on([shape[0], shape[1]], &w_f16, &metal).unwrap(),
                    false,
                )
                .unwrap(),
                bias: None,
            }
        };
        let gqa_f16 = GroupedQueryAttention::<F16, MetalBackend>::from_parts_general(
            to_f16_lin(&gqa_gpu.q_proj),
            to_f16_lin(&gqa_gpu.k_proj),
            to_f16_lin(&gqa_gpu.v_proj),
            to_f16_lin(&gqa_gpu.o_proj),
            None,
            None,
            d_model,
            n_heads,
            n_kv,
            d_head,
        )
        .unwrap();
        let gqa_cpu_no_qk = GroupedQueryAttention::<f32, MoiraiBackend>::from_parts_general(
            coeus_nn::Linear {
                weight: gqa_cpu.q_proj.weight.clone(),
                bias: None,
            },
            coeus_nn::Linear {
                weight: gqa_cpu.k_proj.weight.clone(),
                bias: None,
            },
            coeus_nn::Linear {
                weight: gqa_cpu.v_proj.weight.clone(),
                bias: None,
            },
            coeus_nn::Linear {
                weight: gqa_cpu.o_proj.weight.clone(),
                bias: None,
            },
            None,
            None,
            d_model,
            n_heads,
            n_kv,
            d_head,
        )
        .unwrap();
        let rope_f16 = RotaryEmbedding::<F16, MetalBackend>::new(1024, d_head, 10_000.0).unwrap();

        for &(label, policy, total_len) in &[
            ("full_2tier_f16", KvCachePolicy::Full, 130usize),
            (
                "swa_abs_f16",
                KvCachePolicy::SlidingWindow {
                    window_size: 128,
                    num_sink_tokens: 4,
                    rope_mode: SinkRopeMode::Absolute,
                },
                200,
            ),
            (
                "sparse_paged_tail_f16",
                KvCachePolicy::BlockSparse {
                    top_k_blocks: 2,
                    num_sink_blocks: 1,
                    num_recent_blocks: 1,
                },
                6 * 64 + 17,
            ),
        ] {
            let prompt_len = total_len - 1;
            let x_data: Vec<f32> = (0..(batch * total_len * d_model))
                .map(|i| (((i * 19 + 7) % 37) as f32 - 18.0) * 0.02)
                .collect();
            let xp_f16: Vec<F16> = x_data[..prompt_len * d_model]
                .iter()
                .map(|&v| F16::from_f64(f64::from(v)))
                .collect();
            let xt_f16: Vec<F16> = x_data[prompt_len * d_model..]
                .iter()
                .map(|&v| F16::from_f64(f64::from(v)))
                .collect();
            let mut cc = KvCache::with_policy(policy);
            let mut cg = KvCache::with_policy(policy);
            let _ = gqa_cpu_no_qk
                .forward_with_rope_cache_and_mask_dispatched(
                    &Var::new(
                        Tensor::from_slice_on(
                            [batch, prompt_len, d_model],
                            &x_data[..prompt_len * d_model],
                            &cpu,
                        )
                        .unwrap(),
                        false,
                    )
                    .unwrap(),
                    &rope_cpu,
                    0,
                    Some(&mut cc),
                    None,
                )
                .unwrap();
            let _ = gqa_f16
                .forward_with_rope_cache_and_mask_dispatched(
                    &Var::new(
                        Tensor::from_slice_on([batch, prompt_len, d_model], &xp_f16, &metal)
                            .unwrap(),
                        false,
                    )
                    .unwrap(),
                    &rope_f16,
                    0,
                    Some(&mut cg),
                    None,
                )
                .unwrap();
            let yc = gqa_cpu_no_qk
                .forward_with_rope_cache_and_mask_dispatched(
                    &Var::new(
                        Tensor::from_slice_on(
                            [batch, 1, d_model],
                            &x_data[prompt_len * d_model..],
                            &cpu,
                        )
                        .unwrap(),
                        false,
                    )
                    .unwrap(),
                    &rope_cpu,
                    prompt_len,
                    Some(&mut cc),
                    None,
                )
                .unwrap();
            let yg = gqa_f16
                .forward_with_rope_cache_and_mask_dispatched(
                    &Var::new(
                        Tensor::from_slice_on([batch, 1, d_model], &xt_f16, &metal).unwrap(),
                        false,
                    )
                    .unwrap(),
                    &rope_f16,
                    prompt_len,
                    Some(&mut cg),
                    None,
                )
                .unwrap();
            let yg_f32: Vec<f32> = yg
                .tensor
                .to_vec()
                .unwrap()
                .into_iter()
                .map(|v| v.to_f64() as f32)
                .collect();
            assert_slice_close_f32(&yg_f32, yc.tensor.as_slice(), 2e-2, label);
        }

        // Direct F16 parity check of `score_blocks_quest_stacked_host` vs f64 `quest_upper_bound_dot`.
        use coeus_nn::{quest_upper_bound_dot, score_blocks_quest_stacked_host};
        let q_f32: Vec<f32> = (0..(n_kv * (n_heads / n_kv) * d_head))
            .map(|i| (((i * 7 + 3) % 23) as f32 - 11.0) * 0.05)
            .collect();
        let num_blks = 4usize;
        let kmin_f32: Vec<f32> = (0..(n_kv * num_blks * d_head))
            .map(|i| (((i * 5 + 1) % 19) as f32 - 15.0) * 0.04)
            .collect();
        let kmax_f32: Vec<f32> = kmin_f32
            .iter()
            .enumerate()
            .map(|(i, &lo)| lo + (((i * 3) % 11) as f32 + 1.0) * 0.05)
            .collect();
        let to_f16 = |src: &[f32]| -> Vec<F16> {
            src.iter().map(|&v| F16::from_f64(f64::from(v))).collect()
        };
        let q_g16 =
            Tensor::from_slice_on([n_kv, n_heads / n_kv, d_head], &to_f16(&q_f32), &metal).unwrap();
        let kmin_g16 =
            Tensor::from_slice_on([1, n_kv, num_blks, d_head], &to_f16(&kmin_f32), &metal).unwrap();
        let kmax_g16 =
            Tensor::from_slice_on([1, n_kv, num_blks, d_head], &to_f16(&kmax_f32), &metal).unwrap();
        let gpu_scores = score_blocks_quest_stacked_host(
            &q_g16,
            &kmin_g16,
            &kmax_g16,
            num_blks,
            1,
            n_kv,
            n_heads / n_kv,
            d_head,
            &metal,
        )
        .unwrap();
        let n_rep = n_heads / n_kv;
        for blk in 0..num_blks {
            let mut ref_score = 0.0_f64;
            for h in 0..n_kv {
                let lo: Vec<f64> = (0..d_head)
                    .map(|d| f64::from(kmin_f32[(h * num_blks + blk) * d_head + d]))
                    .collect();
                let hi: Vec<f64> = (0..d_head)
                    .map(|d| f64::from(kmax_f32[(h * num_blks + blk) * d_head + d]))
                    .collect();
                let mut best_rep = f64::NEG_INFINITY;
                for r in 0..n_rep {
                    let qv: Vec<f64> = (0..d_head)
                        .map(|d| f64::from(q_f32[(h * n_rep + r) * d_head + d]))
                        .collect();
                    best_rep = best_rep.max(quest_upper_bound_dot(&qv, &lo, &hi));
                }
                ref_score += best_rep;
            }
            assert!(
                (gpu_scores[blk] - ref_score).abs() < 2e-2,
                "quest_stacked_f16[{blk}]: gpu={} ref={ref_score}",
                gpu_scores[blk]
            );
        }
    }

    // 6. Batch = 2 parity check across Full 2-tier, SlidingWindow Absolute, and BlockSparse paged+tail.
    let batch2 = 2usize;
    for &(label, policy, total_len) in &[
        ("batch2_full_2tier", KvCachePolicy::Full, 130usize),
        (
            "batch2_swa_abs",
            KvCachePolicy::SlidingWindow {
                window_size: 128,
                num_sink_tokens: 4,
                rope_mode: SinkRopeMode::Absolute,
            },
            200,
        ),
        (
            "batch2_sparse_paged_tail",
            KvCachePolicy::BlockSparse {
                top_k_blocks: 2,
                num_sink_blocks: 1,
                num_recent_blocks: 1,
            },
            6 * 64 + 17,
        ),
    ] {
        let prompt_len = total_len - 2;
        let x_data: Vec<f32> = (0..(batch2 * total_len * d_model))
            .map(|i| (((i * 23 + 11) % 43) as f32 - 21.0) * 0.02)
            .collect();
        let stride_t = prompt_len * d_model;
        let mut xp = Vec::with_capacity(batch2 * stride_t);
        for b in 0..batch2 {
            let base = b * total_len * d_model;
            xp.extend_from_slice(&x_data[base..base + stride_t]);
        }
        let mut cc = KvCache::with_policy(policy);
        let mut cg = KvCache::with_policy(policy);
        let _ = gqa_cpu
            .forward_with_rope_and_cache(
                &Var::new(
                    Tensor::from_slice_on([batch2, prompt_len, d_model], &xp, &cpu).unwrap(),
                    false,
                )
                .unwrap(),
                &rope_cpu,
                0,
                Some(&mut cc),
            )
            .unwrap();
        let _ = gqa_gpu
            .forward_with_rope_and_cache(
                &Var::new(
                    Tensor::from_slice_on([batch2, prompt_len, d_model], &xp, &metal).unwrap(),
                    false,
                )
                .unwrap(),
                &rope_gpu,
                0,
                Some(&mut cg),
            )
            .unwrap();
        for pos in prompt_len..total_len {
            let mut xt = Vec::with_capacity(batch2 * d_model);
            for b in 0..batch2 {
                let off = (b * total_len + pos) * d_model;
                xt.extend_from_slice(&x_data[off..off + d_model]);
            }
            let yc = gqa_cpu
                .forward_with_rope_and_cache(
                    &Var::new(
                        Tensor::from_slice_on([batch2, 1, d_model], &xt, &cpu).unwrap(),
                        false,
                    )
                    .unwrap(),
                    &rope_cpu,
                    pos,
                    Some(&mut cc),
                )
                .unwrap();
            let yg = gqa_gpu
                .forward_with_rope_and_cache(
                    &Var::new(
                        Tensor::from_slice_on([batch2, 1, d_model], &xt, &metal).unwrap(),
                        false,
                    )
                    .unwrap(),
                    &rope_gpu,
                    pos,
                    Some(&mut cg),
                )
                .unwrap();
            let yg_host = yg.tensor.to_vec().unwrap();
            assert_slice_close_f32(
                &yg_host,
                yc.tensor.as_slice(),
                2e-4,
                &format!("{label}_pos{pos}"),
            );
        }
    }
}

#[test]
fn metal_zero_d2h_gpu_quest_select_and_decode_parity() {
    use coeus_autograd::Var;
    use coeus_core::NumericElement;
    use coeus_nn::{
        quest_upper_bound_dot, GroupedQueryAttention, KvCache, KvCachePolicy, RotaryEmbedding,
    };
    use coeus_ops::{ElementwiseOps, QuestSelectParams};
    use eunomia::F16;

    let cpu = MoiraiBackend::new();
    let metal = MetalBackend::default();

    // 1. Direct `try_quest_select_blocks_storage` check for both `per_kv_head = true` and `false`
    //    (f32 and F16 when supported).
    let batch = 2usize;
    let n_q = 4usize;
    let n_kv = 2usize;
    let n_rep = n_q / n_kv;
    let d_head = 16usize;
    let num_blocks = 8usize;
    let top_k_blocks = 2usize;
    let num_sink_blocks = 1usize;
    let num_recent_blocks = 1usize;

    let q_data: Vec<f32> = (0..(batch * n_q * d_head))
        .map(|i| (((i * 11 + 3) % 29) as f32 - 14.0) * 0.08)
        .collect();
    let kmin_data: Vec<f32> = (0..(batch * n_kv * num_blocks * d_head))
        .map(|i| (((i * 7 + 5) % 23) as f32 - 15.0) * 0.05)
        .collect();
    let kmax_data: Vec<f32> = kmin_data
        .iter()
        .enumerate()
        .map(|(i, &lo)| lo + (((i * 13 + 1) % 17) as f32 + 1.0) * 0.04)
        .collect();

    // Compute exact host reference block indices.
    let host_select = |per_kv_head: bool| -> Vec<u32> {
        let sink_end = num_sink_blocks.min(num_blocks);
        let recent_start = num_blocks.saturating_sub(num_recent_blocks).max(sink_end);
        let mut head_scores = vec![vec![0.0_f64; num_blocks]; batch * n_kv];
        for b in 0..batch {
            for h in 0..n_kv {
                let row = b * n_kv + h;
                for (blk, slot) in head_scores[row]
                    .iter_mut()
                    .enumerate()
                    .take(recent_start)
                    .skip(sink_end)
                {
                    let base = (row * num_blocks + blk) * d_head;
                    let lo: Vec<f64> = (0..d_head)
                        .map(|d| f64::from(kmin_data[base + d]))
                        .collect();
                    let hi: Vec<f64> = (0..d_head)
                        .map(|d| f64::from(kmax_data[base + d]))
                        .collect();
                    let mut best = f64::NEG_INFINITY;
                    for r in 0..n_rep {
                        let q_base = (b * n_q + h * n_rep + r) * d_head;
                        let qv: Vec<f64> =
                            (0..d_head).map(|d| f64::from(q_data[q_base + d])).collect();
                        best = best.max(quest_upper_bound_dot(&qv, &lo, &hi));
                    }
                    *slot = best;
                }
            }
        }
        let pick_from_scores = |scores: &[f64]| -> Vec<u32> {
            let mut out = Vec::new();
            for i in 0..sink_end {
                out.push(i as u32);
            }
            let mut mid: Vec<(usize, f64)> = (sink_end..recent_start)
                .map(|blk| (blk, scores[blk]))
                .collect();
            mid.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let mut picked: Vec<usize> = mid.into_iter().take(top_k_blocks).map(|p| p.0).collect();
            picked.sort_unstable();
            for blk in picked {
                out.push(blk as u32);
            }
            for i in recent_start..num_blocks {
                out.push(i as u32);
            }
            out
        };
        let mut all = Vec::new();
        if per_kv_head {
            for row_s in &head_scores {
                all.extend(pick_from_scores(row_s));
            }
        } else {
            let mut sum_scores = vec![0.0_f64; num_blocks];
            for row_s in &head_scores {
                for blk in sink_end..recent_start {
                    sum_scores[blk] += row_s[blk];
                }
            }
            let shared = pick_from_scores(&sum_scores);
            for _ in 0..(batch * n_kv) {
                all.extend_from_slice(&shared);
            }
        }
        all
    };

    let q_g = Tensor::from_slice_on([batch * n_kv, n_rep, d_head], &q_data, &metal).unwrap();
    let kmin_g =
        Tensor::from_slice_on([batch, n_kv, num_blocks, d_head], &kmin_data, &metal).unwrap();
    let kmax_g =
        Tensor::from_slice_on([batch, n_kv, num_blocks, d_head], &kmax_data, &metal).unwrap();

    for per_kv_head in [false, true] {
        let params = QuestSelectParams {
            batch,
            n_q,
            n_kv,
            d_head,
            num_blocks,
            top_k_blocks,
            num_sink_blocks,
            num_recent_blocks,
            per_kv_head,
        };
        let bph = params.blocks_per_head();
        let out_buf = metal
            .try_quest_select_blocks_storage(
                q_g.storage(),
                kmin_g.storage(),
                kmax_g.storage(),
                params,
            )
            .expect("MetalBackend must expose try_quest_select_blocks_storage for f32")
            .unwrap();
        let out_t = Tensor::<u32, MetalBackend>::from_raw_parts(
            out_buf,
            coeus_core::Layout::new([batch * n_kv * bph].into()),
        );
        let got = out_t.to_vec().unwrap();
        let expected = host_select(per_kv_head);
        assert_eq!(
            got, expected,
            "f32 quest_select_blocks mismatch (per_kv_head={per_kv_head})"
        );
    }

    if coeus_metal::metal_supports_f16().unwrap_or(false) {
        let to_f16 =
            |s: &[f32]| -> Vec<F16> { s.iter().map(|&v| F16::from_f64(f64::from(v))).collect() };
        let q_g16 =
            Tensor::from_slice_on([batch * n_kv, n_rep, d_head], &to_f16(&q_data), &metal).unwrap();
        let kmin_g16 = Tensor::from_slice_on(
            [batch, n_kv, num_blocks, d_head],
            &to_f16(&kmin_data),
            &metal,
        )
        .unwrap();
        let kmax_g16 = Tensor::from_slice_on(
            [batch, n_kv, num_blocks, d_head],
            &to_f16(&kmax_data),
            &metal,
        )
        .unwrap();
        for per_kv_head in [false, true] {
            let params = QuestSelectParams {
                batch,
                n_q,
                n_kv,
                d_head,
                num_blocks,
                top_k_blocks,
                num_sink_blocks,
                num_recent_blocks,
                per_kv_head,
            };
            let bph = params.blocks_per_head();
            let out_buf = metal
                .try_quest_select_blocks_storage(
                    q_g16.storage(),
                    kmin_g16.storage(),
                    kmax_g16.storage(),
                    params,
                )
                .expect("MetalBackend must expose try_quest_select_blocks_storage for F16")
                .unwrap();
            let out_t = Tensor::<u32, MetalBackend>::from_raw_parts(
                out_buf,
                coeus_core::Layout::new([batch * n_kv * bph].into()),
            );
            let got = out_t.to_vec().unwrap();
            let expected = host_select(per_kv_head);
            assert_eq!(
                got, expected,
                "F16 quest_select_blocks mismatch (per_kv_head={per_kv_head})"
            );
        }
    }

    // 2. End-to-end BlockSparse GQA decode parity (routes through zero-D2H GPU Quest).
    let _ng = coeus_autograd::no_grad_guard();
    assert!(
        !coeus_autograd::is_grad_enabled(),
        "no_grad_guard must disable grad tracking for GPU Quest decode"
    );
    let d_model = 32usize;
    let gqa_cpu = GroupedQueryAttention::<f32, MoiraiBackend>::new(
        d_model, n_q, n_kv, d_head, false, true, 1e-6, 41,
    )
    .unwrap();
    let gqa_gpu = GroupedQueryAttention::<f32, MetalBackend>::new(
        d_model, n_q, n_kv, d_head, false, true, 1e-6, 41,
    )
    .unwrap();
    let rope_cpu = RotaryEmbedding::<f32, MoiraiBackend>::new(1024, d_head, 10_000.0).unwrap();
    let rope_gpu = RotaryEmbedding::<f32, MetalBackend>::new(1024, d_head, 10_000.0).unwrap();
    let policy = KvCachePolicy::BlockSparse {
        top_k_blocks: 2,
        num_sink_blocks: 1,
        num_recent_blocks: 1,
    };

    // Verify `d_head == 0 && out_len > 0` returns all-zero u32s (not stale slab bytes)
    // and overflow returns `Err`.
    {
        let poisoned = Tensor::from_slice_on([8], &[0xDEAD_BEEF_u32; 8], &metal).unwrap();
        let _ = poisoned.to_vec().unwrap();
        drop(poisoned);

        let q_empty = Tensor::<f32, MetalBackend>::zeros_on([0], &metal).unwrap();
        let k_empty = Tensor::<f32, MetalBackend>::zeros_on([0], &metal).unwrap();
        let zero_params = QuestSelectParams {
            batch: 1,
            n_q: 2,
            n_kv: 2,
            d_head: 0,
            num_blocks: 4,
            top_k_blocks: 2,
            num_sink_blocks: 1,
            num_recent_blocks: 1,
            per_kv_head: false,
        };
        let z_len = zero_params.batch * zero_params.n_kv * zero_params.blocks_per_head();
        assert!(z_len > 0);
        let z_buf = metal
            .try_quest_select_blocks_storage(
                q_empty.storage(),
                k_empty.storage(),
                k_empty.storage(),
                zero_params,
            )
            .expect("MetalBackend must expose try_quest_select_blocks_storage")
            .unwrap();
        let z_t = Tensor::<u32, MetalBackend>::from_raw_parts(
            z_buf,
            coeus_core::Layout::new([z_len].into()),
        );
        assert_eq!(z_t.to_vec().unwrap(), vec![0_u32; z_len]);

        let overflow_params = QuestSelectParams {
            batch: usize::MAX,
            n_q: 4,
            n_kv: 2,
            d_head: 16,
            num_blocks: 4,
            top_k_blocks: 2,
            num_sink_blocks: 1,
            num_recent_blocks: 1,
            per_kv_head: false,
        };
        assert!(metal
            .try_quest_select_blocks_storage(
                q_empty.storage(),
                k_empty.storage(),
                k_empty.storage(),
                overflow_params,
            )
            .expect("MetalBackend must expose try_quest_select_blocks_storage")
            .is_err());
    }

    // Confirm zero-D2H GPU Quest dispatches hit the dynamic-offset bind-group cache
    // across consecutive batched decode steps.
    {
        use coeus_metal::{clear_metal_bind_group_cache, metal_bind_group_cache_stats};
        use coeus_ops::BatchControlOps;

        clear_metal_bind_group_cache().unwrap();
        let mut cg = KvCache::with_policy(policy);
        let pre_len = 6 * 64 + 10;
        let x_pre: Vec<f32> = (0..(pre_len * d_model))
            .map(|i| ((i as f32) * 0.03).sin())
            .collect();
        let _ = gqa_gpu
            .forward_with_rope_and_cache(
                &Var::new(
                    Tensor::from_slice_on([1, pre_len, d_model], &x_pre, &metal).unwrap(),
                    false,
                )
                .unwrap(),
                &rope_gpu,
                0,
                Some(&mut cg),
            )
            .unwrap();
        let before = metal_bind_group_cache_stats().unwrap();
        let tok: Vec<f32> = (0..d_model).map(|i| ((i as f32) * 0.07).cos()).collect();
        let tok_var = Var::new(
            Tensor::from_slice_on([1, 1, d_model], &tok, &metal).unwrap(),
            false,
        )
        .unwrap();
        for step in 0..2usize {
            let _ = metal
                .with_batch(|_| {
                    gqa_gpu
                        .forward_with_rope_and_cache(
                            &tok_var,
                            &rope_gpu,
                            pre_len + step,
                            Some(&mut cg),
                        )
                        .map_err(|e| match e {
                            coeus_nn::ModuleError::Backend { source, .. } => source,
                            other => panic!("unexpected module error in GPU Quest decode: {other}"),
                        })
                })
                .unwrap();
        }
        let after = metal_bind_group_cache_stats().unwrap();
        assert!(
            after.hits > before.hits && after.hits + after.misses > before.hits + before.misses,
            "expected Metal bind-group cache activity/hits during batched GPU Quest decode: before={before:?}, after={after:?}"
        );
    }

    for &(bs, total_len, label) in &[
        (1usize, 6 * 64 + 17, "quest_f32_b1_tail17"),
        (1, 6 * 64, "quest_f32_b1_tail0"),
        (2, 6 * 64 + 17, "quest_f32_b2_tail17"),
        (2, 6 * 64, "quest_f32_b2_tail0"),
    ] {
        let prompt_len = total_len - 1;
        let x_data: Vec<f32> = (0..(bs * total_len * d_model))
            .map(|i| (((i * 17 + 9) % 41) as f32 - 20.0) * 0.02)
            .collect();
        let stride_t = prompt_len * d_model;
        let mut xp = Vec::with_capacity(bs * stride_t);
        let mut xt = Vec::with_capacity(bs * d_model);
        for b in 0..bs {
            let base = b * total_len * d_model;
            xp.extend_from_slice(&x_data[base..base + stride_t]);
            xt.extend_from_slice(&x_data[base + stride_t..base + total_len * d_model]);
        }
        let mut cc = KvCache::with_policy(policy);
        let mut cg = KvCache::with_policy(policy);
        let _ = gqa_cpu
            .forward_with_rope_and_cache(
                &Var::new(
                    Tensor::from_slice_on([bs, prompt_len, d_model], &xp, &cpu).unwrap(),
                    false,
                )
                .unwrap(),
                &rope_cpu,
                0,
                Some(&mut cc),
            )
            .unwrap();
        let _ = gqa_gpu
            .forward_with_rope_and_cache(
                &Var::new(
                    Tensor::from_slice_on([bs, prompt_len, d_model], &xp, &metal).unwrap(),
                    false,
                )
                .unwrap(),
                &rope_gpu,
                0,
                Some(&mut cg),
            )
            .unwrap();
        let yc = gqa_cpu
            .forward_with_rope_and_cache(
                &Var::new(
                    Tensor::from_slice_on([bs, 1, d_model], &xt, &cpu).unwrap(),
                    false,
                )
                .unwrap(),
                &rope_cpu,
                prompt_len,
                Some(&mut cc),
            )
            .unwrap();
        let yg = gqa_gpu
            .forward_with_rope_and_cache(
                &Var::new(
                    Tensor::from_slice_on([bs, 1, d_model], &xt, &metal).unwrap(),
                    false,
                )
                .unwrap(),
                &rope_gpu,
                prompt_len,
                Some(&mut cg),
            )
            .unwrap();
        assert_slice_close_f32(
            &yg.tensor.to_vec().unwrap(),
            yc.tensor.as_slice(),
            2e-4,
            label,
        );
    }

    if coeus_metal::metal_supports_f16().unwrap_or(false) {
        let to_f16_lin = |lin: &coeus_nn::Linear<f32, MetalBackend>| {
            let w_f32 = lin.weight.tensor.to_vec().unwrap();
            let shape = lin.weight.tensor.shape().to_vec();
            let w_f16: Vec<F16> = w_f32.iter().map(|&v| F16::from_f64(f64::from(v))).collect();
            coeus_nn::Linear {
                weight: Var::new(
                    Tensor::from_slice_on([shape[0], shape[1]], &w_f16, &metal).unwrap(),
                    false,
                )
                .unwrap(),
                bias: None,
            }
        };
        let gqa_f16 = GroupedQueryAttention::<F16, MetalBackend>::from_parts_general(
            to_f16_lin(&gqa_gpu.q_proj),
            to_f16_lin(&gqa_gpu.k_proj),
            to_f16_lin(&gqa_gpu.v_proj),
            to_f16_lin(&gqa_gpu.o_proj),
            None,
            None,
            d_model,
            n_q,
            n_kv,
            d_head,
        )
        .unwrap();
        let gqa_cpu_no_qk = GroupedQueryAttention::<f32, MoiraiBackend>::from_parts_general(
            coeus_nn::Linear {
                weight: gqa_cpu.q_proj.weight.clone(),
                bias: None,
            },
            coeus_nn::Linear {
                weight: gqa_cpu.k_proj.weight.clone(),
                bias: None,
            },
            coeus_nn::Linear {
                weight: gqa_cpu.v_proj.weight.clone(),
                bias: None,
            },
            coeus_nn::Linear {
                weight: gqa_cpu.o_proj.weight.clone(),
                bias: None,
            },
            None,
            None,
            d_model,
            n_q,
            n_kv,
            d_head,
        )
        .unwrap();
        let rope_f16 = RotaryEmbedding::<F16, MetalBackend>::new(1024, d_head, 10_000.0).unwrap();

        for &(bs, total_len, label) in &[
            (1usize, 6 * 64 + 17, "quest_f16_b1_tail17"),
            (1, 6 * 64, "quest_f16_b1_tail0"),
            (2, 6 * 64 + 17, "quest_f16_b2_tail17"),
            (2, 6 * 64, "quest_f16_b2_tail0"),
        ] {
            let prompt_len = total_len - 1;
            let x_data: Vec<f32> = (0..(bs * total_len * d_model))
                .map(|i| (((i * 23 + 7) % 37) as f32 - 18.0) * 0.02)
                .collect();
            let stride_t = prompt_len * d_model;
            let mut xp = Vec::with_capacity(bs * stride_t);
            let mut xt = Vec::with_capacity(bs * d_model);
            for b in 0..bs {
                let base = b * total_len * d_model;
                xp.extend_from_slice(&x_data[base..base + stride_t]);
                xt.extend_from_slice(&x_data[base + stride_t..base + total_len * d_model]);
            }
            let xp_f16: Vec<F16> = xp.iter().map(|&v| F16::from_f64(f64::from(v))).collect();
            let xt_f16: Vec<F16> = xt.iter().map(|&v| F16::from_f64(f64::from(v))).collect();
            let mut cc = KvCache::with_policy(policy);
            let mut cg = KvCache::with_policy(policy);
            let _ = gqa_cpu_no_qk
                .forward_with_rope_cache_and_mask_dispatched(
                    &Var::new(
                        Tensor::from_slice_on([bs, prompt_len, d_model], &xp, &cpu).unwrap(),
                        false,
                    )
                    .unwrap(),
                    &rope_cpu,
                    0,
                    Some(&mut cc),
                    None,
                )
                .unwrap();
            let _ = gqa_f16
                .forward_with_rope_cache_and_mask_dispatched(
                    &Var::new(
                        Tensor::from_slice_on([bs, prompt_len, d_model], &xp_f16, &metal).unwrap(),
                        false,
                    )
                    .unwrap(),
                    &rope_f16,
                    0,
                    Some(&mut cg),
                    None,
                )
                .unwrap();
            let yc = gqa_cpu_no_qk
                .forward_with_rope_cache_and_mask_dispatched(
                    &Var::new(
                        Tensor::from_slice_on([bs, 1, d_model], &xt, &cpu).unwrap(),
                        false,
                    )
                    .unwrap(),
                    &rope_cpu,
                    prompt_len,
                    Some(&mut cc),
                    None,
                )
                .unwrap();
            let yg = gqa_f16
                .forward_with_rope_cache_and_mask_dispatched(
                    &Var::new(
                        Tensor::from_slice_on([bs, 1, d_model], &xt_f16, &metal).unwrap(),
                        false,
                    )
                    .unwrap(),
                    &rope_f16,
                    prompt_len,
                    Some(&mut cg),
                    None,
                )
                .unwrap();
            let yg_f32: Vec<f32> = yg
                .tensor
                .to_vec()
                .unwrap()
                .into_iter()
                .map(|v| v.to_f64() as f32)
                .collect();
            assert_slice_close_f32(&yg_f32, yc.tensor.as_slice(), 2e-2, label);
        }
    }
}

#[test]
fn metal_hybrid_3_to_1_distillation_end_to_end() {
    use coeus_autograd::{
        distillation_kl_loss_dense, masked_cross_entropy_loss, no_grad_guard, DivergenceKind, Var,
    };
    use coeus_llm::distill::hidden::{
        compute_hidden_distill_loss, HiddenDistillKind, HiddenDistillProjectors,
    };
    use coeus_llm::{CausalLm, HybridCausalLm, HybridConfig, LayerKind};
    use coeus_nn::Module;
    use coeus_ops::BatchControlOps;
    use coeus_optim::AdamW;

    let metal = MetalBackend::default();
    let vocab = 32usize;
    let hidden = 32usize;
    let inter = 64usize;
    let seq_len = 8usize;

    let mut t_cfg = tiny_config(vocab, false);
    t_cfg.num_hidden_layers = 4;
    let teacher = CausalLm::<f32, MetalBackend>::new(t_cfg, 101).unwrap();

    let s_cfg = HybridConfig::three_to_one(vocab, hidden, inter, 1, 4, 2, 8);
    assert_eq!(
        s_cfg.layer_kinds,
        vec![
            LayerKind::GatedDeltaNet,
            LayerKind::GatedDeltaNet,
            LayerKind::GatedDeltaNet,
            LayerKind::FullAttention,
        ]
    );
    let mut student = HybridCausalLm::<f32, MetalBackend>::new(s_cfg, 202).unwrap();

    let input_ids =
        Tensor::from_slice_on([1, seq_len], &[1_u32, 3, 5, 7, 9, 11, 13, 15], &metal).unwrap();
    let targets: Vec<usize> = vec![3, 5, 7, 9, 11, 13, 15, 2];
    let mask = vec![true; seq_len];

    // Precompute teacher logits and hidden taps detached under `no_grad_guard`.
    let (teacher_logits_2d, teacher_taps) = {
        let _ng = no_grad_guard();
        let (t_hidden, t_taps) = teacher
            .forward_hidden_with_taps_u32(&input_ids, 0, &[1, 3])
            .unwrap();
        let t_logits = teacher.project_lm_head(&t_hidden).unwrap();
        let t_logits_2d = t_logits.tensor.reshape([seq_len, vocab]);
        let taps: Vec<Tensor<f32, MetalBackend>> = t_taps.into_iter().map(|v| v.tensor).collect();
        (t_logits_2d, taps)
    };

    let proj = HiddenDistillProjectors::<f32, MetalBackend>::new(2, hidden, hidden, 7).unwrap();
    let named_init = student.named_parameters();
    let mut optimizer = AdamW::new(named_init.clone(), 0.02_f32, 0.9, 0.999, 1e-8, 0.0).unwrap();

    let mut losses = Vec::with_capacity(5);
    for step in 0..5usize {
        let step_loss = metal
            .with_batch(|_| {
                let mut vars = student.parameters();
                for v in &vars {
                    v.zero_grad()?;
                }

                let (s_hidden, s_taps) = student
                    .forward_hidden_with_taps(&input_ids, 0, None, &[1, 3])
                    .map_err(|e| coeus_core::BackendError::Storage {
                        operation: "hybrid_distill_fwd",
                        reason: e.to_string(),
                    })?;
                let s_logits = student.lm_head.forward(&s_hidden).map_err(|e| {
                    coeus_core::BackendError::Storage {
                        operation: "hybrid_distill_head",
                        reason: e.to_string(),
                    }
                })?;
                let s_logits_2d = coeus_autograd::reshape(&s_logits, [seq_len, vocab])?;

                let ce = masked_cross_entropy_loss(&s_logits_2d, &targets, usize::MAX)?;
                let kl = distillation_kl_loss_dense(
                    &s_logits_2d,
                    &teacher_logits_2d,
                    2.0,
                    DivergenceKind::ForwardKl,
                    None,
                )?;
                let h_loss = compute_hidden_distill_loss(
                    &s_taps,
                    &teacher_taps,
                    &mask,
                    &proj,
                    HiddenDistillKind::Cosine,
                    1e-6,
                )
                .map_err(|e| coeus_core::BackendError::Storage {
                    operation: "hybrid_hidden_loss",
                    reason: e,
                })?;

                let total = coeus_autograd::add(&coeus_autograd::add(&ce, &kl)?, &h_loss)?;
                let loss_val = total.tensor.to_vec()?[0];
                assert!(
                    loss_val.is_finite(),
                    "step {step} loss is not finite: {loss_val}"
                );
                total.backward()?;

                if step == 0 {
                    let named_now = student.named_parameters();
                    let mut saw_gdn_grad = [false; 3];
                    let mut saw_attn_grad = false;
                    for p in &named_now {
                        if let Some(g) = p.var.grad() {
                            let gv = g.to_vec()?;
                            assert!(
                                gv.iter().all(|x| x.is_finite()),
                                "non-finite grad on {}",
                                p.name
                            );
                            let max_abs = gv.iter().fold(0.0_f32, |a, &b| a.max(b.abs()));
                            if max_abs > 1e-7 {
                                if p.name.starts_with("model.layers.0.") {
                                    saw_gdn_grad[0] = true;
                                } else if p.name.starts_with("model.layers.1.") {
                                    saw_gdn_grad[1] = true;
                                } else if p.name.starts_with("model.layers.2.") {
                                    saw_gdn_grad[2] = true;
                                } else if p.name.starts_with("model.layers.3.") {
                                    saw_attn_grad = true;
                                }
                            }
                        }
                    }
                    assert!(
                        saw_gdn_grad.into_iter().all(|s| s),
                        "expected non-zero finite grad on ALL three GatedDeltaNet layers: {saw_gdn_grad:?}"
                    );
                    assert!(
                        saw_attn_grad,
                        "expected non-zero finite grad on GroupedQueryAttention layer"
                    );
                }

                let mut live_refs: Vec<&mut Var<f32, MetalBackend>> = vars.iter_mut().collect();
                optimizer.step_external(&mut live_refs)?;
                drop(live_refs);
                student.load_parameters(&vars);
                Ok(loss_val)
            })
            .unwrap();
        losses.push(step_loss);
    }

    for w in losses.windows(2) {
        assert!(
            w[1] < w[0],
            "expected strictly decreasing hybrid distillation loss across 5 steps, got {losses:?}"
        );
    }
}

#[test]
fn metal_unit_lower_tri_inv_node_parity_and_gradcheck() {
    use coeus_autograd::Var;
    use coeus_nn::attention::linear::{
        invert_unit_lower_tri_block_for_test, invert_unit_lower_tri_for_test,
    };
    use eunomia::F16;

    let metal = MetalBackend::default();
    let batch = 2usize;

    // 1. Forward + backward parity vs recursive 2x2 block inversion across len = 4, 17, 32, 64.
    for len in [4usize, 17, 32, 64] {
        let mut a_vals = vec![0.0_f32; batch * len * len];
        let mut g_vals = vec![0.0_f32; batch * len * len];
        for b in 0..batch {
            for r in 0..len {
                for c in 0..len {
                    let idx = (b * len + r) * len + c;
                    let s = ((b * 97 + r * 31 + c * 17) as f32 * 0.23).sin();
                    a_vals[idx] = if c < r { s * 0.12 } else { 0.0 };
                    g_vals[idx] = ((b * 53 + r * 19 + c * 13) as f32 * 0.19).cos() * 0.2;
                }
            }
        }
        let u = Var::new(
            Tensor::from_slice_on([batch, len, len], &g_vals, &metal).unwrap(),
            false,
        )
        .unwrap();
        let a_fused = Var::new(
            Tensor::from_slice_on([batch, len, len], &a_vals, &metal).unwrap(),
            true,
        )
        .unwrap();
        let a_block = Var::new(
            Tensor::from_slice_on([batch, len, len], &a_vals, &metal).unwrap(),
            true,
        )
        .unwrap();

        let t_fused = invert_unit_lower_tri_for_test(&a_fused, batch, len).unwrap();
        let t_block = invert_unit_lower_tri_block_for_test(&a_block, batch, len).unwrap();
        assert_slice_close_f32(
            &t_fused.tensor.to_vec().unwrap(),
            &t_block.tensor.to_vec().unwrap(),
            5e-4,
            &format!("metal_trinv_fwd_len_{len}"),
        );

        coeus_autograd::sum(&coeus_autograd::mul(&t_fused, &u).unwrap())
            .unwrap()
            .backward()
            .unwrap();
        coeus_autograd::sum(&coeus_autograd::mul(&t_block, &u).unwrap())
            .unwrap()
            .backward()
            .unwrap();
        let grad_fused = a_fused.grad().unwrap().to_vec().unwrap();
        let grad_block = a_block.grad().unwrap().to_vec().unwrap();
        // Compare strictly lower-triangular entries (block base case `len <= 4` does not
        // mask diagonal/upper entries of `a` in `(I - a)(I + a^2)`, whereas the fused kernel
        // and `UnitLowerTriInvNode` strictly ignore diagonal and upper triangle).
        for b in 0..batch {
            for r in 0..len {
                for c in 0..r {
                    let idx = (b * len + r) * len + c;
                    let diff = (grad_fused[idx] - grad_block[idx]).abs();
                    assert!(
                        diff <= 5e-4,
                        "metal_trinv_bwd_len_{len} (b={b}, r={r}, c={c}): fused={}, block={}, diff={diff}",
                        grad_fused[idx],
                        grad_block[idx]
                    );
                }
            }
        }

        // 2. Finite-difference gradcheck on strict-lower entries (and verify diag/upper = 0).
        let grad_an = grad_fused;
        for b in 0..batch {
            for r in 0..len {
                for c in r..len {
                    let idx = (b * len + r) * len + c;
                    assert_eq!(
                        grad_an[idx], 0.0,
                        "expected zero grad on diag/upper (len={len}, b={b}, r={r}, c={c})"
                    );
                }
            }
        }
        let eps = 1e-3_f32;
        let probes: Vec<(usize, usize, usize)> = vec![
            (0, 1, 0),
            (batch - 1, len - 1, 0),
            (0, len - 1, len - 2),
            (1, len / 2, (len / 2).saturating_sub(1)),
        ];
        for (b, r, c) in probes {
            let idx = (b * len + r) * len + c;
            let mut ap = a_vals.clone();
            let mut am = a_vals.clone();
            ap[idx] += eps;
            am[idx] -= eps;
            let lp = {
                let _g = coeus_autograd::no_grad_guard();
                let tp = invert_unit_lower_tri_for_test(
                    &Var::new(
                        Tensor::from_slice_on([batch, len, len], &ap, &metal).unwrap(),
                        false,
                    )
                    .unwrap(),
                    batch,
                    len,
                )
                .unwrap();
                coeus_autograd::sum(&coeus_autograd::mul(&tp, &u).unwrap())
                    .unwrap()
                    .tensor
                    .to_vec()
                    .unwrap()[0]
            };
            let lm = {
                let _g = coeus_autograd::no_grad_guard();
                let tm = invert_unit_lower_tri_for_test(
                    &Var::new(
                        Tensor::from_slice_on([batch, len, len], &am, &metal).unwrap(),
                        false,
                    )
                    .unwrap(),
                    batch,
                    len,
                )
                .unwrap();
                coeus_autograd::sum(&coeus_autograd::mul(&tm, &u).unwrap())
                    .unwrap()
                    .tensor
                    .to_vec()
                    .unwrap()[0]
            };
            let fd = (lp - lm) / (2.0 * eps);
            let an = grad_an[idx];
            let err = (an - fd).abs();
            assert!(
                err < 5e-3,
                "metal trinv gradcheck failed (len={len}, b={b}, r={r}, c={c}): an={an} fd={fd} err={err}"
            );
        }
    }

    // 3. Collinear stress test (all strict-lower entries = 0.99) + backward parity at len = 32.
    {
        let len = 32usize;
        let mut a_vals = vec![0.0_f32; batch * len * len];
        let mut g_vals = vec![0.0_f32; batch * len * len];
        for b in 0..batch {
            for r in 0..len {
                for c in 0..len {
                    let idx = (b * len + r) * len + c;
                    if c < r {
                        a_vals[idx] = 0.99;
                    }
                    g_vals[idx] = ((b * 41 + r * 11 + c * 7) as f32 * 0.21).sin() * 0.05;
                }
            }
        }
        let u = Var::new(
            Tensor::from_slice_on([batch, len, len], &g_vals, &metal).unwrap(),
            false,
        )
        .unwrap();
        let a_fused = Var::new(
            Tensor::from_slice_on([batch, len, len], &a_vals, &metal).unwrap(),
            true,
        )
        .unwrap();
        let a_block = Var::new(
            Tensor::from_slice_on([batch, len, len], &a_vals, &metal).unwrap(),
            true,
        )
        .unwrap();
        let t_fused = invert_unit_lower_tri_for_test(&a_fused, batch, len).unwrap();
        let t_block = invert_unit_lower_tri_block_for_test(&a_block, batch, len).unwrap();
        let tf = t_fused.tensor.to_vec().unwrap();
        assert!(tf.iter().all(|v| v.is_finite()));
        assert_slice_close_f32(
            &tf,
            &t_block.tensor.to_vec().unwrap(),
            1e-3,
            "metal_trinv_collinear_099_fwd",
        );

        coeus_autograd::sum(&coeus_autograd::mul(&t_fused, &u).unwrap())
            .unwrap()
            .backward()
            .unwrap();
        coeus_autograd::sum(&coeus_autograd::mul(&t_block, &u).unwrap())
            .unwrap()
            .backward()
            .unwrap();
        let gf = a_fused.grad().unwrap().to_vec().unwrap();
        let gb = a_block.grad().unwrap().to_vec().unwrap();
        assert!(gf.iter().all(|v| v.is_finite()));
        for b in 0..batch {
            for r in 0..len {
                for c in 0..len {
                    let idx = (b * len + r) * len + c;
                    if c < r {
                        let diff = (gf[idx] - gb[idx]).abs();
                        assert!(
                            diff <= 1e-2,
                            "metal_trinv_collinear_099_bwd (b={b}, r={r}, c={c}): fused={}, block={}, diff={diff}",
                            gf[idx],
                            gb[idx]
                        );
                    } else {
                        assert_eq!(gf[idx], 0.0);
                    }
                }
            }
        }
    }

    // 4. F16 forward parity on Metal at len = 17, 32.
    for len in [17usize, 32] {
        let mut a_f16 = vec![F16::from_f32(0.0); batch * len * len];
        for b in 0..batch {
            for r in 0..len {
                for c in 0..len {
                    if c < r {
                        let s = ((b * 73 + r * 29 + c * 13) as f32 * 0.19).sin() * 0.08;
                        a_f16[(b * len + r) * len + c] = F16::from_f32(s);
                    }
                }
            }
        }
        let a_var = Var::new(
            Tensor::from_slice_on([batch, len, len], &a_f16, &metal).unwrap(),
            false,
        )
        .unwrap();
        let t_fused = invert_unit_lower_tri_for_test(&a_var, batch, len).unwrap();
        let t_block = invert_unit_lower_tri_block_for_test(&a_var, batch, len).unwrap();
        let tf: Vec<f32> = t_fused
            .tensor
            .to_vec()
            .unwrap()
            .into_iter()
            .map(|v| v.to_f32())
            .collect();
        let tb: Vec<f32> = t_block
            .tensor
            .to_vec()
            .unwrap()
            .into_iter()
            .map(|v| v.to_f32())
            .collect();
        assert!(tf.iter().all(|v| v.is_finite()));
        assert_slice_close_f32(&tf, &tb, 2e-2, &format!("metal_trinv_f16_fwd_len_{len}"));
    }

    // 5. Multi-consumer gradient accumulation through UnitLowerTriInvNode:
    //    loss = sum(t1 * w1) + sum(t2 * w2) => grad(a) == grad1(a) + grad2(a).
    {
        let len = 8usize;
        let mut a_vals = vec![0.0_f32; batch * len * len];
        let mut w1_vals = vec![0.0_f32; batch * len * len];
        let mut w2_vals = vec![0.0_f32; batch * len * len];
        for b in 0..batch {
            for r in 0..len {
                for c in 0..len {
                    let idx = (b * len + r) * len + c;
                    a_vals[idx] = if c < r {
                        ((b * 43 + r * 17 + c * 11) as f32 * 0.23).sin() * 0.1
                    } else {
                        // Non-zero diagonal/upper entries must be ignored in fwd & bwd.
                        3.5 + (idx as f32) * 0.01
                    };
                    w1_vals[idx] = ((b * 37 + r * 13 + c * 7) as f32 * 0.17).cos() * 0.3;
                    w2_vals[idx] = ((b * 61 + r * 23 + c * 5) as f32 * 0.13).sin() * 0.25;
                }
            }
        }
        let w1 = Var::new(
            Tensor::from_slice_on([batch, len, len], &w1_vals, &metal).unwrap(),
            false,
        )
        .unwrap();
        let w2 = Var::new(
            Tensor::from_slice_on([batch, len, len], &w2_vals, &metal).unwrap(),
            false,
        )
        .unwrap();

        let a_both = Var::new(
            Tensor::from_slice_on([batch, len, len], &a_vals, &metal).unwrap(),
            true,
        )
        .unwrap();
        let t1 = invert_unit_lower_tri_for_test(&a_both, batch, len).unwrap();
        let t2 = invert_unit_lower_tri_for_test(&a_both, batch, len).unwrap();
        // Verify non-zero diagonal/upper entries produced exact unit-lower output.
        let t1_host = t1.tensor.to_vec().unwrap();
        for b in 0..batch {
            for r in 0..len {
                for c in r..len {
                    let expected = if r == c { 1.0 } else { 0.0 };
                    assert_eq!(t1_host[(b * len + r) * len + c], expected);
                }
            }
        }
        let l1 = coeus_autograd::sum(&coeus_autograd::mul(&t1, &w1).unwrap()).unwrap();
        let l2 = coeus_autograd::sum(&coeus_autograd::mul(&t2, &w2).unwrap()).unwrap();
        coeus_autograd::add(&l1, &l2).unwrap().backward().unwrap();
        let g_both = a_both.grad().unwrap().to_vec().unwrap();
        for b in 0..batch {
            for r in 0..len {
                for c in r..len {
                    assert_eq!(g_both[(b * len + r) * len + c], 0.0);
                }
            }
        }

        let a_1 = Var::new(
            Tensor::from_slice_on([batch, len, len], &a_vals, &metal).unwrap(),
            true,
        )
        .unwrap();
        let a_2 = Var::new(
            Tensor::from_slice_on([batch, len, len], &a_vals, &metal).unwrap(),
            true,
        )
        .unwrap();
        let t_1 = invert_unit_lower_tri_for_test(&a_1, batch, len).unwrap();
        let t_2 = invert_unit_lower_tri_for_test(&a_2, batch, len).unwrap();
        coeus_autograd::sum(&coeus_autograd::mul(&t_1, &w1).unwrap())
            .unwrap()
            .backward()
            .unwrap();
        coeus_autograd::sum(&coeus_autograd::mul(&t_2, &w2).unwrap())
            .unwrap()
            .backward()
            .unwrap();
        let g_sum: Vec<f32> = a_1
            .grad()
            .unwrap()
            .to_vec()
            .unwrap()
            .into_iter()
            .zip(a_2.grad().unwrap().to_vec().unwrap())
            .map(|(x, y)| x + y)
            .collect();
        assert_slice_close_f32(&g_both, &g_sum, 1e-5, "metal_trinv_multi_consumer_accum");
    }

    // 6. Non-contiguous input `a` and non-contiguous `grad_out` into UnitLowerTriInvNode.
    {
        let len = 8usize;
        let mut a_raw = vec![0.0_f32; batch * len * len];
        let mut u_raw = vec![0.0_f32; batch * len * len];
        for b in 0..batch {
            for r in 0..len {
                for c in 0..len {
                    let idx = (b * len + r) * len + c;
                    a_raw[idx] = ((b * 29 + r * 11 + c * 7) as f32 * 0.21).sin() * 0.09;
                    u_raw[idx] = ((b * 19 + r * 13 + c * 5) as f32 * 0.17).cos() * 0.2;
                }
            }
        }
        let a_leaf = Var::new(
            Tensor::from_slice_on([batch, len, len], &a_raw, &metal).unwrap(),
            true,
        )
        .unwrap();
        let a_perm = coeus_autograd::permute(&a_leaf, &[0, 2, 1]).unwrap();
        let t_perm = invert_unit_lower_tri_for_test(&a_perm, batch, len).unwrap();
        // Permuted output yields a non-contiguous `grad_out` flowing back into UnitLowerTriInvNode.
        let t_out_perm = coeus_autograd::permute(&t_perm, &[0, 2, 1]).unwrap();
        let u_var = Var::new(
            Tensor::from_slice_on([batch, len, len], &u_raw, &metal).unwrap(),
            false,
        )
        .unwrap();
        coeus_autograd::sum(&coeus_autograd::mul(&t_out_perm, &u_var).unwrap())
            .unwrap()
            .backward()
            .unwrap();
        let g_perm = a_leaf.grad().unwrap().to_vec().unwrap();
        assert!(g_perm.iter().all(|v| v.is_finite()));

        // Compare against contiguous reference with pre-transposed host buffers.
        let mut a_t = vec![0.0_f32; batch * len * len];
        let mut u_t = vec![0.0_f32; batch * len * len];
        for b in 0..batch {
            for r in 0..len {
                for c in 0..len {
                    a_t[(b * len + c) * len + r] = a_raw[(b * len + r) * len + c];
                    u_t[(b * len + c) * len + r] = u_raw[(b * len + r) * len + c];
                }
            }
        }
        let a_ref = Var::new(
            Tensor::from_slice_on([batch, len, len], &a_t, &metal).unwrap(),
            true,
        )
        .unwrap();
        let u_ref = Var::new(
            Tensor::from_slice_on([batch, len, len], &u_t, &metal).unwrap(),
            false,
        )
        .unwrap();
        let t_ref = invert_unit_lower_tri_for_test(&a_ref, batch, len).unwrap();
        coeus_autograd::sum(&coeus_autograd::mul(&t_ref, &u_ref).unwrap())
            .unwrap()
            .backward()
            .unwrap();
        let g_ref_t = a_ref.grad().unwrap().to_vec().unwrap();
        let mut g_ref = vec![0.0_f32; batch * len * len];
        for b in 0..batch {
            for r in 0..len {
                for c in 0..len {
                    g_ref[(b * len + r) * len + c] = g_ref_t[(b * len + c) * len + r];
                }
            }
        }
        assert_slice_close_f32(&g_perm, &g_ref, 1e-5, "metal_trinv_noncontig_io");
    }

    // 7. len > 64 fallback path on Metal (len = 65) + no_grad / requires_grad=false check.
    {
        let len = 65usize;
        let mut a_vals = vec![0.0_f32; len * len];
        for r in 0..len {
            for c in 0..r {
                a_vals[r * len + c] = ((r * 31 + c * 17) as f32 * 0.23).sin() * 0.05;
            }
        }
        let a_var = Var::new(
            Tensor::from_slice_on([1, len, len], &a_vals, &metal).unwrap(),
            false,
        )
        .unwrap();
        let t_fb = invert_unit_lower_tri_for_test(&a_var, 1, len).unwrap();
        let t_blk = invert_unit_lower_tri_block_for_test(&a_var, 1, len).unwrap();
        assert!(t_fb.grad.is_none());
        assert_slice_close_f32(
            &t_fb.tensor.to_vec().unwrap(),
            &t_blk.tensor.to_vec().unwrap(),
            1e-4,
            "metal_trinv_len65_fallback",
        );

        let _ng = coeus_autograd::no_grad_guard();
        let a_ng = Var::new(
            Tensor::from_slice_on([1, 8, 8], &vec![0.01_f32; 64], &metal).unwrap(),
            true,
        )
        .unwrap();
        let t_ng = invert_unit_lower_tri_for_test(&a_ng, 1, 8).unwrap();
        assert!(t_ng.grad.is_none());
    }
}

#[test]
fn metal_batched_chunkwise_gla_and_gdn_parity_all_lengths() {
    use coeus_autograd::Var;
    use coeus_nn::{GatedDeltaNet, GatedLinearAttention, RecurrentState};

    let metal = MetalBackend::default();
    let d_model = 12usize;
    let n_heads = 2usize;
    let d_k = 4usize;
    let d_v = 4usize;
    let batch = 2usize;
    let chunk_size = 32usize;
    let gla = GatedLinearAttention::<f32, MetalBackend>::new(
        d_model, n_heads, d_k, d_v, chunk_size, 1e-6, 31,
    )
    .unwrap();
    let gdn =
        GatedDeltaNet::<f32, MetalBackend>::new(d_model, n_heads, d_k, d_v, chunk_size, 1e-6, 37)
            .unwrap();

    for seq in [1usize, 17, 32, 64, 71, 135] {
        let x_data: Vec<f32> = (0..batch * seq * d_model)
            .map(|i| (((i * 19 + 13) % 97) as f32 - 48.0) * 0.03)
            .collect();
        let u_data: Vec<f32> = (0..batch * seq * d_model)
            .map(|i| (((i * 23 + 7) % 67) as f32 - 33.0) * 0.02)
            .collect();
        let u = Var::new(
            Tensor::from_slice_on([batch, seq, d_model], &u_data, &metal).unwrap(),
            false,
        )
        .unwrap();

        // GLA forward + backward parity (with state) and forward parity (without state).
        let x_r = Var::new(
            Tensor::from_slice_on([batch, seq, d_model], &x_data, &metal).unwrap(),
            true,
        )
        .unwrap();
        let x_c = Var::new(
            Tensor::from_slice_on([batch, seq, d_model], &x_data, &metal).unwrap(),
            true,
        )
        .unwrap();
        let mut sr = RecurrentState::new();
        let mut sc = RecurrentState::new();
        let yr = gla.forward_recurrent(&x_r, Some(&mut sr)).unwrap();
        let yc = gla.forward_chunkwise(&x_c, Some(&mut sc)).unwrap();
        assert_slice_close_f32(
            &yc.tensor.to_vec().unwrap(),
            &yr.tensor.to_vec().unwrap(),
            2e-4,
            &format!("metal_gla_seq_{seq}_fwd"),
        );
        assert_slice_close_f32(
            &sc.state.as_ref().unwrap().to_vec().unwrap(),
            &sr.state.as_ref().unwrap().to_vec().unwrap(),
            2e-4,
            &format!("metal_gla_seq_{seq}_state"),
        );
        coeus_autograd::sum(&coeus_autograd::mul(&yr, &u).unwrap())
            .unwrap()
            .backward()
            .unwrap();
        coeus_autograd::sum(&coeus_autograd::mul(&yc, &u).unwrap())
            .unwrap()
            .backward()
            .unwrap();
        assert_slice_close_f32(
            &x_c.grad().unwrap().to_vec().unwrap(),
            &x_r.grad().unwrap().to_vec().unwrap(),
            5e-4,
            &format!("metal_gla_seq_{seq}_bwd"),
        );
        let x_ns = Var::new(
            Tensor::from_slice_on([batch, seq, d_model], &x_data, &metal).unwrap(),
            false,
        )
        .unwrap();
        let yc_ns = gla.forward_chunkwise(&x_ns, None).unwrap();
        assert_slice_close_f32(
            &yc_ns.tensor.to_vec().unwrap(),
            &yr.tensor.to_vec().unwrap(),
            2e-4,
            &format!("metal_gla_seq_{seq}_no_state"),
        );

        // GDN forward + backward parity (with state) and forward parity (without state).
        let x_r = Var::new(
            Tensor::from_slice_on([batch, seq, d_model], &x_data, &metal).unwrap(),
            true,
        )
        .unwrap();
        let x_c = Var::new(
            Tensor::from_slice_on([batch, seq, d_model], &x_data, &metal).unwrap(),
            true,
        )
        .unwrap();
        let mut sr = RecurrentState::new();
        let mut sc = RecurrentState::new();
        let yr = gdn.forward_recurrent(&x_r, Some(&mut sr)).unwrap();
        let yc = gdn.forward_chunkwise(&x_c, Some(&mut sc)).unwrap();
        assert_slice_close_f32(
            &yc.tensor.to_vec().unwrap(),
            &yr.tensor.to_vec().unwrap(),
            2e-4,
            &format!("metal_gdn_seq_{seq}_fwd"),
        );
        assert_slice_close_f32(
            &sc.state.as_ref().unwrap().to_vec().unwrap(),
            &sr.state.as_ref().unwrap().to_vec().unwrap(),
            2e-4,
            &format!("metal_gdn_seq_{seq}_state"),
        );
        coeus_autograd::sum(&coeus_autograd::mul(&yr, &u).unwrap())
            .unwrap()
            .backward()
            .unwrap();
        coeus_autograd::sum(&coeus_autograd::mul(&yc, &u).unwrap())
            .unwrap()
            .backward()
            .unwrap();
        assert_slice_close_f32(
            &x_c.grad().unwrap().to_vec().unwrap(),
            &x_r.grad().unwrap().to_vec().unwrap(),
            5e-4,
            &format!("metal_gdn_seq_{seq}_bwd"),
        );
        let yc_ns = gdn.forward_chunkwise(&x_ns, None).unwrap();
        assert_slice_close_f32(
            &yc_ns.tensor.to_vec().unwrap(),
            &yr.tensor.to_vec().unwrap(),
            2e-4,
            &format!("metal_gdn_seq_{seq}_no_state"),
        );
    }

    // Extra Metal coverage: seq == 0, single-chunk state=None backward (!need_any_state_upd),
    // two consecutive forward_chunkwise calls with rem > 0, and asymmetric d_k != d_v.
    let x0 = Var::new(
        Tensor::zeros_on([batch, 0, d_model], &metal).unwrap(),
        false,
    )
    .unwrap();
    assert_eq!(
        gla.forward_chunkwise(&x0, None).unwrap().tensor.shape(),
        &[batch, 0, d_model]
    );
    assert_eq!(
        gdn.forward_chunkwise(&x0, None).unwrap().tensor.shape(),
        &[batch, 0, d_model]
    );

    // Single full chunk (seq == chunk_size == 32) with state=None backward.
    let x32_data: Vec<f32> = (0..batch * 32 * d_model)
        .map(|i| (((i * 31 + 11) % 89) as f32 - 44.0) * 0.03)
        .collect();
    let u32_data: Vec<f32> = (0..batch * 32 * d_model)
        .map(|i| (((i * 17 + 9) % 61) as f32 - 30.0) * 0.02)
        .collect();
    let u32 = Var::new(
        Tensor::from_slice_on([batch, 32, d_model], &u32_data, &metal).unwrap(),
        false,
    )
    .unwrap();
    let xr = Var::new(
        Tensor::from_slice_on([batch, 32, d_model], &x32_data, &metal).unwrap(),
        true,
    )
    .unwrap();
    let xc = Var::new(
        Tensor::from_slice_on([batch, 32, d_model], &x32_data, &metal).unwrap(),
        true,
    )
    .unwrap();
    let yr = gdn.forward_recurrent(&xr, None).unwrap();
    let yc = gdn.forward_chunkwise(&xc, None).unwrap();
    coeus_autograd::sum(&coeus_autograd::mul(&yr, &u32).unwrap())
        .unwrap()
        .backward()
        .unwrap();
    coeus_autograd::sum(&coeus_autograd::mul(&yc, &u32).unwrap())
        .unwrap()
        .backward()
        .unwrap();
    assert_slice_close_f32(
        &xc.grad().unwrap().to_vec().unwrap(),
        &xr.grad().unwrap().to_vec().unwrap(),
        5e-4,
        "metal_gdn_single_chunk_no_state_bwd",
    );

    // Multi-call RecurrentState propagation with rem > 0: (seq=17) then (seq=19) vs (seq=36).
    let gdn_asym =
        GatedDeltaNet::<f32, MetalBackend>::new(d_model, n_heads, 4, 6, 8, 1e-6, 53).unwrap();
    let x36_data: Vec<f32> = (0..batch * 36 * d_model)
        .map(|i| (((i * 23 + 3) % 97) as f32 - 48.0) * 0.03)
        .collect();
    let x17_data: Vec<f32> = (0..batch)
        .flat_map(|b| {
            let base = b * 36 * d_model;
            x36_data[base..base + 17 * d_model].iter().copied()
        })
        .collect();
    let x19_data: Vec<f32> = (0..batch)
        .flat_map(|b| {
            let base = b * 36 * d_model;
            x36_data[base + 17 * d_model..base + 36 * d_model]
                .iter()
                .copied()
        })
        .collect();
    let x36 = Var::new(
        Tensor::from_slice_on([batch, 36, d_model], &x36_data, &metal).unwrap(),
        false,
    )
    .unwrap();
    let x17 = Var::new(
        Tensor::from_slice_on([batch, 17, d_model], &x17_data, &metal).unwrap(),
        false,
    )
    .unwrap();
    let x19 = Var::new(
        Tensor::from_slice_on([batch, 19, d_model], &x19_data, &metal).unwrap(),
        false,
    )
    .unwrap();
    let mut s_full = RecurrentState::new();
    let y_full = gdn_asym.forward_recurrent(&x36, Some(&mut s_full)).unwrap();
    let mut s_split = RecurrentState::new();
    let _y1 = gdn_asym
        .forward_chunkwise(&x17, Some(&mut s_split))
        .unwrap();
    let y2 = gdn_asym
        .forward_chunkwise(&x19, Some(&mut s_split))
        .unwrap();
    assert_eq!(s_split.total_seen(), 36);
    assert_slice_close_f32(
        &s_split.state.as_ref().unwrap().to_vec().unwrap(),
        &s_full.state.as_ref().unwrap().to_vec().unwrap(),
        2e-4,
        "metal_gdn_asym_multicall_state",
    );
    let y_full_host = y_full.tensor.to_vec().unwrap();
    let y_full_tail: Vec<f32> = (0..batch)
        .flat_map(|b| {
            let base = b * 36 * d_model;
            y_full_host[base + 17 * d_model..base + 36 * d_model]
                .iter()
                .copied()
        })
        .collect();
    assert_slice_close_f32(
        &y2.tensor.to_vec().unwrap(),
        &y_full_tail,
        2e-4,
        "metal_gdn_asym_multicall_tail_out",
    );
}

#[ignore]
#[test]
fn bench_metal_hybrid_vs_gqa_distill_and_prefill() {
    use coeus_autograd::{
        distillation_kl_loss_dense, masked_cross_entropy_loss, no_grad_guard, DivergenceKind,
    };
    use coeus_llm::distill::hidden::{
        compute_hidden_distill_loss, HiddenDistillKind, HiddenDistillProjectors,
    };
    use coeus_llm::{HybridCausalLm, HybridConfig, LayerKind};
    use coeus_nn::Module;
    use coeus_ops::BatchControlOps;
    use coeus_optim::AdamW;
    use std::io::Write;
    use std::time::Instant;

    let metal = MetalBackend::default();
    let vocab = 512usize;
    let d_model = 256usize;
    let inter = 512usize;
    let n_heads = 4usize;
    let n_kv = 4usize;
    let d_head = 64usize;
    let seq = 64usize;

    let mut hybrid_cfg =
        HybridConfig::three_to_one(vocab, d_model, inter, 1, n_heads, n_kv, d_head);
    hybrid_cfg.max_position_embeddings = 1024;
    hybrid_cfg.linear_chunk_size = 32;

    let mut gqa_cfg = hybrid_cfg.clone();
    gqa_cfg.layer_kinds = vec![LayerKind::FullAttention; 4];

    let teacher = HybridCausalLm::<f32, MetalBackend>::new(gqa_cfg.clone(), 101).unwrap();
    let ids_64: Vec<u32> = (0..seq).map(|i| ((i * 7 + 1) % vocab) as u32).collect();
    let targets: Vec<usize> = (0..seq).map(|i| (i * 7 + 2) % vocab).collect();
    let mask = vec![true; seq];
    let input_64 = Tensor::from_slice_on([1, seq], &ids_64, &metal).unwrap();

    let (teacher_logits_2d, teacher_taps) = {
        let _ng = no_grad_guard();
        let (t_hidden, t_taps) = teacher
            .forward_hidden_with_taps(&input_64, 0, None, &[1, 3])
            .unwrap();
        let t_logits = teacher.lm_head.forward(&t_hidden).unwrap();
        let t_logits_2d = t_logits.tensor.reshape([seq, vocab]);
        let taps: Vec<Tensor<f32, MetalBackend>> = t_taps.into_iter().map(|v| v.tensor).collect();
        (t_logits_2d, taps)
    };

    let proj = HiddenDistillProjectors::<f32, MetalBackend>::new(2, d_model, d_model, 7).unwrap();

    #[allow(clippy::too_many_arguments)]
    fn bench_distill_student(
        label: &str,
        mut student: HybridCausalLm<f32, MetalBackend>,
        metal: &MetalBackend,
        input_64: &Tensor<u32, MetalBackend>,
        targets: &[usize],
        mask: &[bool],
        teacher_logits_2d: &Tensor<f32, MetalBackend>,
        teacher_taps: &[Tensor<f32, MetalBackend>],
        proj: &HiddenDistillProjectors<f32, MetalBackend>,
        seq: usize,
        vocab: usize,
    ) -> (f64, Vec<f32>, HybridCausalLm<f32, MetalBackend>) {
        let named_init = student.named_parameters();
        let mut optimizer = AdamW::new(named_init, 0.01_f32, 0.9, 0.999, 1e-8, 0.0).unwrap();
        // Drop initial parameter clones so `trainable_vars_mut()` has `Arc::strong_count == 1`
        // from step 0 onward (matching `DistillationTrainer` zero-COW in-place updates).
        optimizer.params.clear();
        let mut losses = Vec::with_capacity(6);
        let mut timed_ms = Vec::with_capacity(5);

        for step in 0..6usize {
            let t0 = Instant::now();
            let step_loss = metal
                .with_batch(|_| {
                    for v in student.trainable_vars_mut() {
                        v.zero_grad()?;
                    }
                    let loss_val = {
                        let (s_hidden, s_taps) = student
                            .forward_hidden_with_taps(input_64, 0, None, &[1, 3])
                            .map_err(|e| coeus_core::BackendError::Storage {
                                operation: "bench_hybrid_distill_fwd",
                                reason: e.to_string(),
                            })?;
                        let s_logits = student.lm_head.forward(&s_hidden).map_err(|e| {
                            coeus_core::BackendError::Storage {
                                operation: "bench_hybrid_distill_head",
                                reason: e.to_string(),
                            }
                        })?;
                        let s_logits_2d = coeus_autograd::reshape(&s_logits, [seq, vocab])?;
                        let ce = masked_cross_entropy_loss(&s_logits_2d, targets, usize::MAX)?;
                        let kl = distillation_kl_loss_dense(
                            &s_logits_2d,
                            teacher_logits_2d,
                            2.0,
                            DivergenceKind::ForwardKl,
                            None,
                        )?;
                        let h_loss = compute_hidden_distill_loss(
                            &s_taps,
                            teacher_taps,
                            mask,
                            proj,
                            HiddenDistillKind::Cosine,
                            1e-6,
                        )
                        .map_err(|e| {
                            coeus_core::BackendError::Storage {
                                operation: "bench_hybrid_hidden_loss",
                                reason: e,
                            }
                        })?;
                        let total = coeus_autograd::add(&coeus_autograd::add(&ce, &kl)?, &h_loss)?;
                        let loss_val = total.tensor.to_vec()?[0];
                        assert!(
                            loss_val.is_finite(),
                            "{label} step {step} non-finite loss: {loss_val}"
                        );
                        total.backward()?;
                        loss_val
                    };
                    let mut live_refs = student.trainable_vars_mut();
                    optimizer.step_external(&mut live_refs)?;
                    Ok(loss_val)
                })
                .unwrap();
            let _ = student.norm.weight.tensor.to_vec().unwrap();
            let dt_ms = t0.elapsed().as_secs_f64() * 1000.0;
            losses.push(step_loss);
            if step >= 1 {
                timed_ms.push(dt_ms);
            }
        }
        let mean_ms = timed_ms.iter().sum::<f64>() / timed_ms.len() as f64;
        let _ = writeln!(
            std::io::stdout().lock(),
            "[{label} distill seq={seq}] {mean_ms:.2} ms/step | loss {:.4} -> {:.4} | step_ms={timed_ms:.2?}",
            losses[0],
            losses[losses.len() - 1],
        );
        (mean_ms, losses, student)
    }

    let student_hybrid = HybridCausalLm::<f32, MetalBackend>::new(hybrid_cfg, 202).unwrap();
    let student_gqa = HybridCausalLm::<f32, MetalBackend>::new(gqa_cfg, 202).unwrap();

    let (hybrid_step_ms, _, student_hybrid) = bench_distill_student(
        "Hybrid 3:1",
        student_hybrid,
        &metal,
        &input_64,
        &targets,
        &mask,
        &teacher_logits_2d,
        &teacher_taps,
        &proj,
        seq,
        vocab,
    );
    let (gqa_step_ms, _, student_gqa) = bench_distill_student(
        "Pure-GQA",
        student_gqa,
        &metal,
        &input_64,
        &targets,
        &mask,
        &teacher_logits_2d,
        &teacher_taps,
        &proj,
        seq,
        vocab,
    );

    let _ng = no_grad_guard();
    let ids_1024: Vec<u32> = (0..1024).map(|i| ((i * 13 + 3) % vocab) as u32).collect();
    let input_1024 = Tensor::from_slice_on([1, 1024], &ids_1024, &metal).unwrap();

    fn bench_prefill(
        label: &str,
        model: &HybridCausalLm<f32, MetalBackend>,
        metal: &MetalBackend,
        input_1024: &Tensor<u32, MetalBackend>,
    ) -> f64 {
        let mut runs = Vec::with_capacity(3);
        for iter in 0..4usize {
            let t0 = Instant::now();
            let hidden = metal
                .with_batch(|_| {
                    let (h, _) = model
                        .forward_hidden_with_taps(input_1024, 0, None, &[])
                        .map_err(|e| coeus_core::BackendError::Storage {
                            operation: "bench_prefill_1024",
                            reason: e.to_string(),
                        })?;
                    Ok(h)
                })
                .unwrap();
            let _ = hidden.tensor.to_vec().unwrap();
            let dt_ms = t0.elapsed().as_secs_f64() * 1000.0;
            if iter >= 1 {
                runs.push(dt_ms);
            }
        }
        runs.sort_by(f64::total_cmp);
        let median = runs[1];
        let _ = writeln!(
            std::io::stdout().lock(),
            "[{label} prefill N=1024] median={median:.2} ms (runs={runs:.2?})"
        );
        median
    }

    let hybrid_prefill_ms = bench_prefill("Hybrid 3:1", &student_hybrid, &metal, &input_1024);
    let gqa_prefill_ms = bench_prefill("Pure-GQA", &student_gqa, &metal, &input_1024);
    let _ = writeln!(
        std::io::stdout().lock(),
        "[Summary d=256 L=4] distill: Hybrid={hybrid_step_ms:.2} ms/step vs Pure-GQA={gqa_step_ms:.2} ms/step | prefill(N=1024): Hybrid={hybrid_prefill_ms:.2} ms vs Pure-GQA={gqa_prefill_ms:.2} ms ({:.2}x)",
        gqa_prefill_ms / hybrid_prefill_ms.max(1e-9),
    );
}

#[ignore]
#[test]
fn bench_metal_qwen3_telemetry() {
    use coeus_metal::{
        clear_metal_bind_group_cache, metal_bind_group_cache_stats, metal_storage_pool_stats,
    };
    use std::io::Write;
    use std::path::Path;

    let dir = std::env::var_os("COEUS_QWEN_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../.local_runs/qwen3-0.6b")
        });
    if !dir.exists() {
        let _ = writeln!(
            std::io::stderr().lock(),
            "skipping bench_metal_qwen3_telemetry: model directory {} not found",
            dir.display()
        );
        return;
    }

    let mut model =
        CausalLm::<eunomia::F16, MetalBackend>::from_safetensors_dir_inference(&dir).unwrap();
    let tokenizer = coeus_llm::pipeline::load_tokenizer(Some(&dir)).unwrap();
    let mut stop_token_ids = Vec::new();
    if let Some(eos) = tokenizer.eos_token_id() {
        stop_token_ids.push(eos);
    }

    // (a) 64-tok f16 greedy run with BindGroupCacheStats and StoragePoolStats deltas.
    model.config.kv_sparse_top_k = None;
    model.config.sliding_window = None;
    model.config.num_sink_tokens = 0;

    let mut prompt_64 = Vec::new();
    prompt_64.extend(tokenizer.encode("<|im_start|>user\n"));
    prompt_64
        .extend(tokenizer.encode("Explain acoustic impedance Z = rho * c in medical ultrasound."));
    prompt_64.extend(tokenizer.encode("<|im_end|>\n<|im_start|>assistant\n"));

    clear_metal_bind_group_cache().unwrap();
    let pool_before = metal_storage_pool_stats().unwrap();
    let cache_before = metal_bind_group_cache_stats().unwrap();
    let out_64 = generate_with_metrics(
        &model,
        &prompt_64,
        &GenerationConfig {
            max_new_tokens: 64,
            temperature: 0.0,
            repetition_penalty: 1.0,
            stop_token_ids,
            ..GenerationConfig::default()
        },
    )
    .unwrap();
    let cache_after = metal_bind_group_cache_stats().unwrap();
    let pool_after = metal_storage_pool_stats().unwrap();

    let c_hits = cache_after.hits.saturating_sub(cache_before.hits);
    let c_misses = cache_after.misses.saturating_sub(cache_before.misses);
    let c_evict = cache_after.evictions.saturating_sub(cache_before.evictions);
    let c_total = c_hits + c_misses;
    let c_hit_pct = if c_total > 0 {
        100.0 * (c_hits as f64) / (c_total as f64)
    } else {
        0.0
    };
    let p_hits = pool_after.hits.saturating_sub(pool_before.hits);
    let p_misses = pool_after.misses.saturating_sub(pool_before.misses);
    let p_evict = pool_after.evictions.saturating_sub(pool_before.evictions);
    let _ = writeln!(
        std::io::stdout().lock(),
        "[Qwen3-0.6B f16 64-tok] prompt_tokens={} decode_tokens={} prefill_ms={:.1} decode_ms={:.1} tok_per_sec={:.2}",
        prompt_64.len(),
        out_64.decode_tokens,
        out_64.prefill_ms,
        out_64.decode_ms,
        out_64.tok_per_sec,
    );
    let _ = writeln!(
        std::io::stdout().lock(),
        "[Qwen3-0.6B BindGroupCache delta] +hits={c_hits} +misses={c_misses} hit%={c_hit_pct:.2}% +evictions={c_evict} entries={}",
        cache_after.entries,
    );
    let _ = writeln!(
        std::io::stdout().lock(),
        "[Qwen3-0.6B StoragePool delta] +hits={p_hits} +misses={p_misses} +evictions={p_evict} pooled_bytes={} peak_bytes={}",
        pool_after.pooled_bytes,
        pool_after.peak_bytes,
    );

    // (b) Exact 499-tok prompt: Full vs Quest (top_k=2, s=64), max_new_tokens=128.
    let prefix = tokenizer.encode("<|im_start|>user\n");
    let suffix = tokenizer.encode("<|im_end|>\n<|im_start|>assistant\n");
    let body_unit = tokenizer.encode(
        "Acoustic impedance Z = rho * c governs reflection and transmission at tissue interfaces, while frequency-dependent attenuation alpha(f) and the nonlinearity parameter B/A shape harmonic imaging and HIFU thermal dose modeling. ",
    );
    let target_len = 499usize;
    let body_target = target_len - prefix.len() - suffix.len();
    let mut prompt_499 = Vec::with_capacity(target_len);
    prompt_499.extend_from_slice(&prefix);
    while prompt_499.len() < prefix.len() + body_target {
        let rem = (prefix.len() + body_target) - prompt_499.len();
        let take = rem.min(body_unit.len());
        prompt_499.extend_from_slice(&body_unit[..take]);
    }
    prompt_499.extend_from_slice(&suffix);
    assert_eq!(prompt_499.len(), target_len);

    for (label, kv_sparse_top_k, num_sink_tokens) in
        [("Full", None, 0usize), ("Quest top_k=2 s=64", Some(2), 64)]
    {
        model.config.kv_sparse_top_k = kv_sparse_top_k;
        model.config.sliding_window = None;
        model.config.num_sink_tokens = num_sink_tokens;

        clear_metal_bind_group_cache().unwrap();
        let cb = metal_bind_group_cache_stats().unwrap();
        let out = generate_with_metrics(
            &model,
            &prompt_499,
            &GenerationConfig {
                max_new_tokens: 128,
                temperature: 0.0,
                repetition_penalty: 1.0,
                stop_token_ids: Vec::new(),
                ..GenerationConfig::default()
            },
        )
        .unwrap();
        let ca = metal_bind_group_cache_stats().unwrap();
        let hits = ca.hits.saturating_sub(cb.hits);
        let misses = ca.misses.saturating_sub(cb.misses);
        let evict = ca.evictions.saturating_sub(cb.evictions);
        let total = hits + misses;
        let hit_pct = if total > 0 {
            100.0 * (hits as f64) / (total as f64)
        } else {
            0.0
        };
        let _ = writeln!(
            std::io::stdout().lock(),
            "[Qwen3-0.6B 499-tok {label}] prompt_tokens={} decode_tokens={} prefill_ms={:.1} decode_ms={:.1} tok_per_sec={:.2} | BindGroupCache +hits={hits} +misses={misses} hit%={hit_pct:.2}% +evictions={evict}",
            prompt_499.len(),
            out.decode_tokens,
            out.prefill_ms,
            out.decode_ms,
            out.tok_per_sec,
        );
    }
}

#[ignore]
#[test]
fn bench_metal_qwen_like_prefill_and_decode() {
    use coeus_metal::{
        clear_metal_bind_group_cache, metal_bind_group_cache_stats, metal_storage_pool_stats,
    };
    use coeus_tensor::StateDict;
    use std::io::Write;

    if !metal_supports_f16().unwrap_or(false) {
        let _ = writeln!(
            std::io::stderr().lock(),
            "skipping bench_metal_qwen_like_prefill_and_decode: Metal ShaderF16 unsupported"
        );
        return;
    }

    let metal = MetalBackend::default();
    let mut cfg = CausalLmConfig::tiny_scratch(151_936);
    cfg.hidden_size = 1024;
    cfg.intermediate_size = 3072;
    cfg.num_hidden_layers = 28;
    cfg.num_attention_heads = 16;
    cfg.num_key_value_heads = 8;
    cfg.head_dim = 128;
    cfg.max_position_embeddings = 2048;
    cfg.rms_norm_eps = 1e-6;
    cfg.rope_theta = 1_000_000.0;
    cfg.attention_bias = false;
    cfg.qk_norm = true;
    cfg.tie_word_embeddings = true;

    let q_dim = cfg.num_attention_heads * cfg.head_dim;
    let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    let max_matrix = cfg.vocab_size * cfg.hidden_size;
    let w_host: Vec<eunomia::F16> = (0..max_matrix)
        .map(|i| eunomia::F16::from_f64(((i % 251) as f64 - 125.0) * 0.0002))
        .collect();
    let norm_hidden = vec![eunomia::F16::from_f64(1.0); cfg.hidden_size];
    let norm_head = vec![eunomia::F16::from_f64(1.0); cfg.head_dim];

    let mut state = StateDict::<eunomia::F16, MetalBackend>::default();
    let make_w = |shape: &[usize]| {
        let n: usize = shape.iter().product();
        Tensor::from_slice_on(shape, &w_host[..n], &metal).unwrap()
    };
    state.tensors.insert(
        "model.embed_tokens.weight".to_owned(),
        make_w(&[cfg.vocab_size, cfg.hidden_size]),
    );
    state.tensors.insert(
        "model.norm.weight".to_owned(),
        Tensor::from_slice_on([cfg.hidden_size], &norm_hidden, &metal).unwrap(),
    );
    for i in 0..cfg.num_hidden_layers {
        let p = format!("model.layers.{i}");
        state.tensors.insert(
            format!("{p}.input_layernorm.weight"),
            Tensor::from_slice_on([cfg.hidden_size], &norm_hidden, &metal).unwrap(),
        );
        state.tensors.insert(
            format!("{p}.post_attention_layernorm.weight"),
            Tensor::from_slice_on([cfg.hidden_size], &norm_hidden, &metal).unwrap(),
        );
        state.tensors.insert(
            format!("{p}.self_attn.q_proj.weight"),
            make_w(&[q_dim, cfg.hidden_size]),
        );
        state.tensors.insert(
            format!("{p}.self_attn.k_proj.weight"),
            make_w(&[kv_dim, cfg.hidden_size]),
        );
        state.tensors.insert(
            format!("{p}.self_attn.v_proj.weight"),
            make_w(&[kv_dim, cfg.hidden_size]),
        );
        state.tensors.insert(
            format!("{p}.self_attn.o_proj.weight"),
            make_w(&[cfg.hidden_size, q_dim]),
        );
        state.tensors.insert(
            format!("{p}.self_attn.q_norm.weight"),
            Tensor::from_slice_on([cfg.head_dim], &norm_head, &metal).unwrap(),
        );
        state.tensors.insert(
            format!("{p}.self_attn.k_norm.weight"),
            Tensor::from_slice_on([cfg.head_dim], &norm_head, &metal).unwrap(),
        );
        state.tensors.insert(
            format!("{p}.mlp.gate_proj.weight"),
            make_w(&[cfg.intermediate_size, cfg.hidden_size]),
        );
        state.tensors.insert(
            format!("{p}.mlp.up_proj.weight"),
            make_w(&[cfg.intermediate_size, cfg.hidden_size]),
        );
        state.tensors.insert(
            format!("{p}.mlp.down_proj.weight"),
            make_w(&[cfg.hidden_size, cfg.intermediate_size]),
        );
    }
    drop(w_host);

    let mut model =
        CausalLm::<eunomia::F16, MetalBackend>::from_state_dict(cfg, &mut state, false).unwrap();
    let prompt_499: Vec<usize> = (0..499).map(|i| (i * 131 + 7) % 151_936).collect();

    for (label, sliding_window, kv_sparse_top_k, num_sink_tokens) in [
        ("Full", None, None, 0usize),
        ("SWA+Sink(128,4)", Some(128), None, 4),
        ("Quest(top_k=2,s=64)", None, Some(2), 64),
    ] {
        model.config.sliding_window = sliding_window;
        model.config.kv_sparse_top_k = kv_sparse_top_k;
        model.config.num_sink_tokens = num_sink_tokens;

        clear_metal_bind_group_cache().unwrap();
        let cb = metal_bind_group_cache_stats().unwrap();
        let pb = metal_storage_pool_stats().unwrap();
        let out = generate_with_metrics(
            &model,
            &prompt_499,
            &GenerationConfig {
                max_new_tokens: 128,
                temperature: 0.0,
                repetition_penalty: 1.0,
                stop_token_ids: Vec::new(),
                ..GenerationConfig::default()
            },
        )
        .unwrap();
        let ca = metal_bind_group_cache_stats().unwrap();
        let pa = metal_storage_pool_stats().unwrap();
        let c_hits = ca.hits.saturating_sub(cb.hits);
        let c_misses = ca.misses.saturating_sub(cb.misses);
        let c_evict = ca.evictions.saturating_sub(cb.evictions);
        let c_total = c_hits + c_misses;
        let c_hit_pct = if c_total > 0 {
            100.0 * (c_hits as f64) / (c_total as f64)
        } else {
            0.0
        };
        let p_hits = pa.hits.saturating_sub(pb.hits);
        let p_misses = pa.misses.saturating_sub(pb.misses);
        let p_evict = pa.evictions.saturating_sub(pb.evictions);
        let _ = writeln!(
            std::io::stdout().lock(),
            "[Qwen-like 499-tok F16 {label}] prefill_ms={:.1} decode_ms={:.1} tok_per_sec={:.2} decode_tokens={} | BindGroupCache +hits={c_hits} +misses={c_misses} hit%={c_hit_pct:.2}% +evictions={c_evict} entries={} | StoragePool +hits={p_hits} +misses={p_misses} +evictions={p_evict} pooled_bytes={} peak_bytes={}",
            out.prefill_ms,
            out.decode_ms,
            out.tok_per_sec,
            out.decode_tokens,
            ca.entries,
            pa.pooled_bytes,
            pa.peak_bytes,
        );
    }
}

#[test]
fn metal_kv_cache_clone_mid_tail_diverges_across_seal_64_f32_and_f16() {
    use coeus_autograd::Var;
    use coeus_nn::{
        GroupedQueryAttention, KvCache, KvCachePolicy, Linear, RotaryEmbedding, SinkRopeMode,
    };
    use eunomia::F16;

    let cpu = MoiraiBackend::new();
    let metal = MetalBackend::default();
    let _ng = coeus_autograd::no_grad_guard();

    let d_model = 16usize;
    let n_heads = 4usize;
    let n_kv = 2usize;
    let d_head = 4usize;
    let gqa_cpu = GroupedQueryAttention::<f32, MoiraiBackend>::new(
        d_model, n_heads, n_kv, d_head, false, true, 1e-6, 411,
    )
    .unwrap();
    let gqa_gpu = GroupedQueryAttention::<f32, MetalBackend>::new(
        d_model, n_heads, n_kv, d_head, false, true, 1e-6, 411,
    )
    .unwrap();
    let rope_cpu = RotaryEmbedding::<f32, MoiraiBackend>::new(256, d_head, 10_000.0).unwrap();
    let rope_gpu = RotaryEmbedding::<f32, MetalBackend>::new(256, d_head, 10_000.0).unwrap();

    let total = 68usize;
    let prefix: Vec<f32> = (0..(17 * d_model))
        .map(|i| ((i as f32) * 0.031).sin() * 0.2)
        .collect();
    let branch_a: Vec<f32> = (0..((total - 17) * d_model))
        .map(|i| ((i as f32) * 0.053 + 0.4).cos() * 0.2)
        .collect();
    let branch_b: Vec<f32> = (0..((total - 17) * d_model))
        .map(|i| ((i as f32) * 0.079 - 0.9).sin() * 0.25)
        .collect();

    let mut full_a = prefix.clone();
    full_a.extend_from_slice(&branch_a);
    let mut full_b = prefix.clone();
    full_b.extend_from_slice(&branch_b);
    let ref_a = gqa_cpu
        .forward_with_rope_and_cache(
            &Var::new(
                Tensor::from_slice_on([1, total, d_model], &full_a, &cpu).unwrap(),
                false,
            )
            .unwrap(),
            &rope_cpu,
            0,
            None,
        )
        .unwrap();
    let ref_b = gqa_cpu
        .forward_with_rope_and_cache(
            &Var::new(
                Tensor::from_slice_on([1, total, d_model], &full_b, &cpu).unwrap(),
                false,
            )
            .unwrap(),
            &rope_cpu,
            0,
            None,
        )
        .unwrap();

    for &(label, policy) in &[
        ("full", KvCachePolicy::Full),
        (
            "sparse",
            KvCachePolicy::BlockSparse {
                top_k_blocks: 1,
                num_sink_blocks: 0,
                num_recent_blocks: 1,
            },
        ),
        (
            "swa_128",
            KvCachePolicy::SlidingWindow {
                window_size: 128,
                num_sink_tokens: 4,
                rope_mode: SinkRopeMode::Absolute,
            },
        ),
    ] {
        let mut c_a = KvCache::with_policy(policy);
        for t in 0..17 {
            let xt = Var::new(
                Tensor::from_slice_on(
                    [1, 1, d_model],
                    &prefix[t * d_model..(t + 1) * d_model],
                    &metal,
                )
                .unwrap(),
                false,
            )
            .unwrap();
            let _ = gqa_gpu
                .forward_with_rope_and_cache(&xt, &rope_gpu, t, Some(&mut c_a))
                .unwrap();
        }
        let mut c_b = c_a.clone();
        for step in 17..total {
            let off = (step - 17) * d_model;
            let xa = Var::new(
                Tensor::from_slice_on([1, 1, d_model], &branch_a[off..off + d_model], &metal)
                    .unwrap(),
                false,
            )
            .unwrap();
            let xb = Var::new(
                Tensor::from_slice_on([1, 1, d_model], &branch_b[off..off + d_model], &metal)
                    .unwrap(),
                false,
            )
            .unwrap();
            let ya = gqa_gpu
                .forward_with_rope_and_cache(&xa, &rope_gpu, step, Some(&mut c_a))
                .unwrap();
            let yb = gqa_gpu
                .forward_with_rope_and_cache(&xb, &rope_gpu, step, Some(&mut c_b))
                .unwrap();
            if matches!(step, 62 | 63 | 64 | 65 | 67) {
                assert_slice_close_f32(
                    &ya.tensor.to_vec().unwrap(),
                    &ref_a.tensor.as_slice()[step * d_model..(step + 1) * d_model],
                    2e-3,
                    &format!("metal_f32_{label}_a_{step}"),
                );
                assert_slice_close_f32(
                    &yb.tensor.to_vec().unwrap(),
                    &ref_b.tensor.as_slice()[step * d_model..(step + 1) * d_model],
                    2e-3,
                    &format!("metal_f32_{label}_b_{step}"),
                );
            }
        }
        let empty_g = Tensor::<f32, MetalBackend>::zeros_on([1, n_kv, 0, d_head], &metal).unwrap();
        let (ma_k, _) = c_a.clone().append(&empty_g, &empty_g).unwrap();
        let (mb_k, _) = c_b.clone().append(&empty_g, &empty_g).unwrap();
        assert_ne!(ma_k.to_vec().unwrap(), mb_k.to_vec().unwrap());
    }

    if metal_supports_f16().unwrap_or(false) {
        let to_f16_lin = |lin: &Linear<f32, MetalBackend>| {
            let w_f32 = lin.weight.tensor.to_vec().unwrap();
            let sh = lin.weight.tensor.shape().to_vec();
            let w_f16: Vec<F16> = w_f32.iter().map(|&v| F16::from_f64(f64::from(v))).collect();
            Linear {
                weight: Var::new(
                    Tensor::from_slice_on([sh[0], sh[1]], &w_f16, &metal).unwrap(),
                    false,
                )
                .unwrap(),
                bias: None,
            }
        };
        let gqa_f16 = GroupedQueryAttention::<F16, MetalBackend>::from_parts_general(
            to_f16_lin(&gqa_gpu.q_proj),
            to_f16_lin(&gqa_gpu.k_proj),
            to_f16_lin(&gqa_gpu.v_proj),
            to_f16_lin(&gqa_gpu.o_proj),
            None,
            None,
            d_model,
            n_heads,
            n_kv,
            d_head,
        )
        .unwrap();
        let gqa_cpu_no_qk = GroupedQueryAttention::<f32, MoiraiBackend>::from_parts_general(
            Linear {
                weight: gqa_cpu.q_proj.weight.clone(),
                bias: None,
            },
            Linear {
                weight: gqa_cpu.k_proj.weight.clone(),
                bias: None,
            },
            Linear {
                weight: gqa_cpu.v_proj.weight.clone(),
                bias: None,
            },
            Linear {
                weight: gqa_cpu.o_proj.weight.clone(),
                bias: None,
            },
            None,
            None,
            d_model,
            n_heads,
            n_kv,
            d_head,
        )
        .unwrap();
        let rope_f16 = RotaryEmbedding::<F16, MetalBackend>::new(256, d_head, 10_000.0).unwrap();
        let ref_a16 = gqa_cpu_no_qk
            .forward_with_rope_and_cache(
                &Var::new(
                    Tensor::from_slice_on([1, total, d_model], &full_a, &cpu).unwrap(),
                    false,
                )
                .unwrap(),
                &rope_cpu,
                0,
                None,
            )
            .unwrap();
        let ref_b16 = gqa_cpu_no_qk
            .forward_with_rope_and_cache(
                &Var::new(
                    Tensor::from_slice_on([1, total, d_model], &full_b, &cpu).unwrap(),
                    false,
                )
                .unwrap(),
                &rope_cpu,
                0,
                None,
            )
            .unwrap();

        let to_f16 =
            |s: &[f32]| -> Vec<F16> { s.iter().map(|&v| F16::from_f64(f64::from(v))).collect() };
        let mut c_a = KvCache::<F16, MetalBackend>::new();
        for t in 0..17 {
            let xt = Var::new(
                Tensor::from_slice_on(
                    [1, 1, d_model],
                    &to_f16(&prefix[t * d_model..(t + 1) * d_model]),
                    &metal,
                )
                .unwrap(),
                false,
            )
            .unwrap();
            let _ = gqa_f16
                .forward_with_rope_cache_and_mask_dispatched(
                    &xt,
                    &rope_f16,
                    t,
                    Some(&mut c_a),
                    None,
                )
                .unwrap();
        }
        let mut c_b = c_a.clone();
        for step in 17..total {
            let off = (step - 17) * d_model;
            let xa = Var::new(
                Tensor::from_slice_on(
                    [1, 1, d_model],
                    &to_f16(&branch_a[off..off + d_model]),
                    &metal,
                )
                .unwrap(),
                false,
            )
            .unwrap();
            let xb = Var::new(
                Tensor::from_slice_on(
                    [1, 1, d_model],
                    &to_f16(&branch_b[off..off + d_model]),
                    &metal,
                )
                .unwrap(),
                false,
            )
            .unwrap();
            let ya = gqa_f16
                .forward_with_rope_cache_and_mask_dispatched(
                    &xa,
                    &rope_f16,
                    step,
                    Some(&mut c_a),
                    None,
                )
                .unwrap();
            let yb = gqa_f16
                .forward_with_rope_cache_and_mask_dispatched(
                    &xb,
                    &rope_f16,
                    step,
                    Some(&mut c_b),
                    None,
                )
                .unwrap();
            if matches!(step, 62 | 63 | 64 | 65 | 67) {
                let ya_f32: Vec<f32> = ya
                    .tensor
                    .to_vec()
                    .unwrap()
                    .into_iter()
                    .map(|v| v.to_f64() as f32)
                    .collect();
                let yb_f32: Vec<f32> = yb
                    .tensor
                    .to_vec()
                    .unwrap()
                    .into_iter()
                    .map(|v| v.to_f64() as f32)
                    .collect();
                assert_slice_close_f32(
                    &ya_f32,
                    &ref_a16.tensor.as_slice()[step * d_model..(step + 1) * d_model],
                    2e-2,
                    &format!("metal_f16_a_{step}"),
                );
                assert_slice_close_f32(
                    &yb_f32,
                    &ref_b16.tensor.as_slice()[step * d_model..(step + 1) * d_model],
                    2e-2,
                    &format!("metal_f16_b_{step}"),
                );
            }
        }
        let empty_g16 =
            Tensor::<F16, MetalBackend>::zeros_on([1, n_kv, 0, d_head], &metal).unwrap();
        let (ma_k, _) = c_a.clone().append(&empty_g16, &empty_g16).unwrap();
        let (mb_k, _) = c_b.clone().append(&empty_g16, &empty_g16).unwrap();
        assert_ne!(
            ma_k.to_vec()
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            mb_k.to_vec()
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            "F16 cloned caches must remain isolated past seal 64"
        );
    }
}

#[test]
fn metal_kv_cache_multi_token_chunk_on_partial_tail_f32_and_f16() {
    use coeus_autograd::Var;
    use coeus_nn::{
        GroupedQueryAttention, KvCache, KvCachePolicy, Linear, RotaryEmbedding, SinkRopeMode,
    };
    use eunomia::F16;

    let cpu = MoiraiBackend::new();
    let metal = MetalBackend::default();
    let _ng = coeus_autograd::no_grad_guard();

    let d_model = 16usize;
    let n_heads = 4usize;
    let n_kv = 2usize;
    let d_head = 4usize;
    let gqa_cpu = GroupedQueryAttention::<f32, MoiraiBackend>::new(
        d_model, n_heads, n_kv, d_head, false, true, 1e-6, 512,
    )
    .unwrap();
    let gqa_gpu = GroupedQueryAttention::<f32, MetalBackend>::new(
        d_model, n_heads, n_kv, d_head, false, true, 1e-6, 512,
    )
    .unwrap();
    let rope_cpu = RotaryEmbedding::<f32, MoiraiBackend>::new(256, d_head, 10_000.0).unwrap();
    let rope_gpu = RotaryEmbedding::<f32, MetalBackend>::new(256, d_head, 10_000.0).unwrap();

    for &(init_tail, chunk_len) in &[(10usize, 5usize), (50, 20), (50, 14)] {
        let tot = init_tail + chunk_len + 1;
        let x_data: Vec<f32> = (0..(tot * d_model))
            .map(|i| ((i as f32) * 0.041).sin() * 0.2)
            .collect();
        let y_ref = gqa_cpu
            .forward_with_rope_and_cache(
                &Var::new(
                    Tensor::from_slice_on([1, tot, d_model], &x_data, &cpu).unwrap(),
                    false,
                )
                .unwrap(),
                &rope_cpu,
                0,
                None,
            )
            .unwrap();

        for &(label, policy) in &[
            ("full", KvCachePolicy::Full),
            (
                "sparse",
                KvCachePolicy::BlockSparse {
                    top_k_blocks: 1,
                    num_sink_blocks: 0,
                    num_recent_blocks: 1,
                },
            ),
            (
                "swa_128",
                KvCachePolicy::SlidingWindow {
                    window_size: 128,
                    num_sink_tokens: 4,
                    rope_mode: SinkRopeMode::Absolute,
                },
            ),
        ] {
            let mut cache = KvCache::with_policy(policy);
            for t in 0..init_tail {
                let xt = Var::new(
                    Tensor::from_slice_on(
                        [1, 1, d_model],
                        &x_data[t * d_model..(t + 1) * d_model],
                        &metal,
                    )
                    .unwrap(),
                    false,
                )
                .unwrap();
                let _ = gqa_gpu
                    .forward_with_rope_and_cache(&xt, &rope_gpu, t, Some(&mut cache))
                    .unwrap();
            }
            let x_chunk = Var::new(
                Tensor::from_slice_on(
                    [1, chunk_len, d_model],
                    &x_data[init_tail * d_model..(init_tail + chunk_len) * d_model],
                    &metal,
                )
                .unwrap(),
                false,
            )
            .unwrap();
            let y_chunk = gqa_gpu
                .forward_with_rope_and_cache(&x_chunk, &rope_gpu, init_tail, Some(&mut cache))
                .unwrap();
            assert_slice_close_f32(
                &y_chunk.tensor.to_vec().unwrap(),
                &y_ref.tensor.as_slice()[init_tail * d_model..(init_tail + chunk_len) * d_model],
                2e-3,
                &format!("metal_f32_{label}_init{init_tail}_chunk{chunk_len}"),
            );
            let empty_g =
                Tensor::<f32, MetalBackend>::zeros_on([1, n_kv, 0, d_head], &metal).unwrap();
            let (mk, mv) = cache.clone().append(&empty_g, &empty_g).unwrap();
            assert_eq!(mk.shape()[2], init_tail + chunk_len);
            assert_eq!(mv.shape()[2], init_tail + chunk_len);

            let pos = init_tail + chunk_len;
            let x_next = Var::new(
                Tensor::from_slice_on(
                    [1, 1, d_model],
                    &x_data[pos * d_model..(pos + 1) * d_model],
                    &metal,
                )
                .unwrap(),
                false,
            )
            .unwrap();
            let y_next = gqa_gpu
                .forward_with_rope_and_cache(&x_next, &rope_gpu, pos, Some(&mut cache))
                .unwrap();
            assert_slice_close_f32(
                &y_next.tensor.to_vec().unwrap(),
                &y_ref.tensor.as_slice()[pos * d_model..(pos + 1) * d_model],
                2e-3,
                &format!("metal_f32_{label}_init{init_tail}_chunk{chunk_len}_next"),
            );
        }
    }

    if metal_supports_f16().unwrap_or(false) {
        let to_f16_lin = |lin: &Linear<f32, MetalBackend>| {
            let w_f32 = lin.weight.tensor.to_vec().unwrap();
            let sh = lin.weight.tensor.shape().to_vec();
            let w_f16: Vec<F16> = w_f32.iter().map(|&v| F16::from_f64(f64::from(v))).collect();
            Linear {
                weight: Var::new(
                    Tensor::from_slice_on([sh[0], sh[1]], &w_f16, &metal).unwrap(),
                    false,
                )
                .unwrap(),
                bias: None,
            }
        };
        let gqa_f16 = GroupedQueryAttention::<F16, MetalBackend>::from_parts_general(
            to_f16_lin(&gqa_gpu.q_proj),
            to_f16_lin(&gqa_gpu.k_proj),
            to_f16_lin(&gqa_gpu.v_proj),
            to_f16_lin(&gqa_gpu.o_proj),
            None,
            None,
            d_model,
            n_heads,
            n_kv,
            d_head,
        )
        .unwrap();
        let gqa_cpu_no_qk = GroupedQueryAttention::<f32, MoiraiBackend>::from_parts_general(
            Linear {
                weight: gqa_cpu.q_proj.weight.clone(),
                bias: None,
            },
            Linear {
                weight: gqa_cpu.k_proj.weight.clone(),
                bias: None,
            },
            Linear {
                weight: gqa_cpu.v_proj.weight.clone(),
                bias: None,
            },
            Linear {
                weight: gqa_cpu.o_proj.weight.clone(),
                bias: None,
            },
            None,
            None,
            d_model,
            n_heads,
            n_kv,
            d_head,
        )
        .unwrap();
        let rope_f16 = RotaryEmbedding::<F16, MetalBackend>::new(256, d_head, 10_000.0).unwrap();
        let to_f16 =
            |s: &[f32]| -> Vec<F16> { s.iter().map(|&v| F16::from_f64(f64::from(v))).collect() };

        for &(init_tail, chunk_len) in &[(10usize, 5usize), (50, 20)] {
            let tot = init_tail + chunk_len + 1;
            let x_data: Vec<f32> = (0..(tot * d_model))
                .map(|i| ((i as f32) * 0.041).sin() * 0.2)
                .collect();
            let y_ref = gqa_cpu_no_qk
                .forward_with_rope_and_cache(
                    &Var::new(
                        Tensor::from_slice_on([1, tot, d_model], &x_data, &cpu).unwrap(),
                        false,
                    )
                    .unwrap(),
                    &rope_cpu,
                    0,
                    None,
                )
                .unwrap();

            let mut cache = KvCache::<F16, MetalBackend>::new();
            for t in 0..init_tail {
                let xt = Var::new(
                    Tensor::from_slice_on(
                        [1, 1, d_model],
                        &to_f16(&x_data[t * d_model..(t + 1) * d_model]),
                        &metal,
                    )
                    .unwrap(),
                    false,
                )
                .unwrap();
                let _ = gqa_f16
                    .forward_with_rope_cache_and_mask_dispatched(
                        &xt,
                        &rope_f16,
                        t,
                        Some(&mut cache),
                        None,
                    )
                    .unwrap();
            }
            let x_chunk = Var::new(
                Tensor::from_slice_on(
                    [1, chunk_len, d_model],
                    &to_f16(&x_data[init_tail * d_model..(init_tail + chunk_len) * d_model]),
                    &metal,
                )
                .unwrap(),
                false,
            )
            .unwrap();
            let y_chunk = gqa_f16
                .forward_with_rope_cache_and_mask_dispatched(
                    &x_chunk,
                    &rope_f16,
                    init_tail,
                    Some(&mut cache),
                    None,
                )
                .unwrap();
            let y_chunk_f32: Vec<f32> = y_chunk
                .tensor
                .to_vec()
                .unwrap()
                .into_iter()
                .map(|v| v.to_f64() as f32)
                .collect();
            assert_slice_close_f32(
                &y_chunk_f32,
                &y_ref.tensor.as_slice()[init_tail * d_model..(init_tail + chunk_len) * d_model],
                2e-2,
                &format!("metal_f16_init{init_tail}_chunk{chunk_len}"),
            );
            let empty_g16 =
                Tensor::<F16, MetalBackend>::zeros_on([1, n_kv, 0, d_head], &metal).unwrap();
            let (mk, _) = cache.clone().append(&empty_g16, &empty_g16).unwrap();
            assert_eq!(mk.shape()[2], init_tail + chunk_len);

            let pos = init_tail + chunk_len;
            let x_next = Var::new(
                Tensor::from_slice_on(
                    [1, 1, d_model],
                    &to_f16(&x_data[pos * d_model..(pos + 1) * d_model]),
                    &metal,
                )
                .unwrap(),
                false,
            )
            .unwrap();
            let y_next = gqa_f16
                .forward_with_rope_cache_and_mask_dispatched(
                    &x_next,
                    &rope_f16,
                    pos,
                    Some(&mut cache),
                    None,
                )
                .unwrap();
            let y_next_f32: Vec<f32> = y_next
                .tensor
                .to_vec()
                .unwrap()
                .into_iter()
                .map(|v| v.to_f64() as f32)
                .collect();
            assert_slice_close_f32(
                &y_next_f32,
                &y_ref.tensor.as_slice()[pos * d_model..(pos + 1) * d_model],
                2e-2,
                &format!("metal_f16_init{init_tail}_chunk{chunk_len}_next"),
            );
        }
    }
}

#[test]
fn metal_quest_decode_from_len_1_across_block_growth_and_swa_eviction_boundaries() {
    use coeus_autograd::Var;
    use coeus_nn::{
        GroupedQueryAttention, KvCache, KvCachePolicy, Linear, RotaryEmbedding, SinkRopeMode,
    };
    use eunomia::F16;

    let cpu = MoiraiBackend::new();
    let metal = MetalBackend::default();
    let _ng = coeus_autograd::no_grad_guard();

    let d_model = 16usize;
    let n_heads = 4usize;
    let n_kv = 2usize;
    let d_head = 4usize;
    let gqa_cpu = GroupedQueryAttention::<f32, MoiraiBackend>::new(
        d_model, n_heads, n_kv, d_head, false, true, 1e-6, 613,
    )
    .unwrap();
    let gqa_gpu = GroupedQueryAttention::<f32, MetalBackend>::new(
        d_model, n_heads, n_kv, d_head, false, true, 1e-6, 613,
    )
    .unwrap();
    let rope_cpu = RotaryEmbedding::<f32, MoiraiBackend>::new(512, d_head, 10_000.0).unwrap();
    let rope_gpu = RotaryEmbedding::<f32, MetalBackend>::new(512, d_head, 10_000.0).unwrap();

    // 1. Quest BlockSparse decode from len = 1 across 64, 128, 192, 256+ boundaries.
    let total_quest = 270usize;
    let x_quest: Vec<f32> = (0..(total_quest * d_model))
        .map(|i| ((i as f32) * 0.019).sin() * 0.25)
        .collect();
    let quest_policy = KvCachePolicy::BlockSparse {
        top_k_blocks: 1,
        num_sink_blocks: 1,
        num_recent_blocks: 1,
    };
    let mut qc_cpu = KvCache::with_policy(quest_policy);
    let mut qc_gpu = KvCache::with_policy(quest_policy);
    for t in 0..total_quest {
        let slice = &x_quest[t * d_model..(t + 1) * d_model];
        let xc = Var::new(
            Tensor::from_slice_on([1, 1, d_model], slice, &cpu).unwrap(),
            false,
        )
        .unwrap();
        let xg = Var::new(
            Tensor::from_slice_on([1, 1, d_model], slice, &metal).unwrap(),
            false,
        )
        .unwrap();
        let yc = gqa_cpu
            .forward_with_rope_and_cache(&xc, &rope_cpu, t, Some(&mut qc_cpu))
            .unwrap();
        let yg = gqa_gpu
            .forward_with_rope_and_cache(&xg, &rope_gpu, t, Some(&mut qc_gpu))
            .unwrap();
        if matches!(t, 0 | 63 | 64 | 127 | 128 | 191 | 192 | 255 | 256 | 269) {
            assert_slice_close_f32(
                &yg.tensor.to_vec().unwrap(),
                yc.tensor.as_slice(),
                3e-3,
                &format!("metal_quest_len1_step_{t}"),
            );
            let empty_c =
                Tensor::<f32, MoiraiBackend>::zeros_on([1, n_kv, 0, d_head], &cpu).unwrap();
            let empty_g =
                Tensor::<f32, MetalBackend>::zeros_on([1, n_kv, 0, d_head], &metal).unwrap();
            let (mk_c, _) = qc_cpu.clone().append(&empty_c, &empty_c).unwrap();
            let (mk_g, _) = qc_gpu.clone().append(&empty_g, &empty_g).unwrap();
            assert_eq!(mk_g.shape(), mk_c.shape());
            assert_slice_close_f32(
                &mk_g.to_vec().unwrap(),
                mk_c.as_slice(),
                3e-3,
                &format!("metal_quest_materialize_{t}"),
            );
        }
    }

    // 2. SlidingWindow (window_size = 32 < 64 vs window_size = 128 >= 64) across eviction boundary.
    for &(window_size, num_sink_tokens, total) in
        &[(32usize, 4usize, 75usize), (32, 0, 75), (128, 4, 210)]
    {
        let swa_policy = KvCachePolicy::SlidingWindow {
            window_size,
            num_sink_tokens,
            rope_mode: SinkRopeMode::Absolute,
        };
        let mut sc_cpu = KvCache::with_policy(swa_policy);
        let mut sc_gpu = KvCache::with_policy(swa_policy);
        for t in 0..total {
            let slice = &x_quest[t * d_model..(t + 1) * d_model];
            let xc = Var::new(
                Tensor::from_slice_on([1, 1, d_model], slice, &cpu).unwrap(),
                false,
            )
            .unwrap();
            let xg = Var::new(
                Tensor::from_slice_on([1, 1, d_model], slice, &metal).unwrap(),
                false,
            )
            .unwrap();
            let yc = gqa_cpu
                .forward_with_rope_and_cache(&xc, &rope_cpu, t, Some(&mut sc_cpu))
                .unwrap();
            let yg = gqa_gpu
                .forward_with_rope_and_cache(&xg, &rope_gpu, t, Some(&mut sc_gpu))
                .unwrap();
            if t == 31 || t == 35 || t == 64 || t == 128 || t == 195 || t == total - 1 {
                assert_slice_close_f32(
                    &yg.tensor.to_vec().unwrap(),
                    yc.tensor.as_slice(),
                    3e-3,
                    &format!("metal_swa_w{window_size}_s{num_sink_tokens}_t{t}"),
                );
            }
        }
        let empty_c = Tensor::<f32, MoiraiBackend>::zeros_on([1, n_kv, 0, d_head], &cpu).unwrap();
        let empty_g = Tensor::<f32, MetalBackend>::zeros_on([1, n_kv, 0, d_head], &metal).unwrap();
        let (mk_c, _) = sc_cpu.clone().append(&empty_c, &empty_c).unwrap();
        let (mk_g, _) = sc_gpu.clone().append(&empty_g, &empty_g).unwrap();
        assert_slice_close_f32(
            &mk_g.to_vec().unwrap(),
            mk_c.as_slice(),
            3e-3,
            &format!("metal_swa_mat_w{window_size}_s{num_sink_tokens}"),
        );
    }

    // 2b. SlidingWindow CacheRelative (32 < 64 and 128 >= 64) across eviction boundary.
    for &(window_size, num_sink_tokens, total) in &[(32usize, 4usize, 75usize), (128, 4, 210)] {
        let swa_rel = KvCachePolicy::SlidingWindow {
            window_size,
            num_sink_tokens,
            rope_mode: SinkRopeMode::CacheRelative,
        };
        let mut rc_cpu = KvCache::with_policy(swa_rel);
        let mut rc_gpu = KvCache::with_policy(swa_rel);
        for t in 0..total {
            let slice = &x_quest[t * d_model..(t + 1) * d_model];
            let xc = Var::new(
                Tensor::from_slice_on([1, 1, d_model], slice, &cpu).unwrap(),
                false,
            )
            .unwrap();
            let xg = Var::new(
                Tensor::from_slice_on([1, 1, d_model], slice, &metal).unwrap(),
                false,
            )
            .unwrap();
            let yc = gqa_cpu
                .forward_with_rope_and_cache(&xc, &rope_cpu, t, Some(&mut rc_cpu))
                .unwrap();
            let yg = gqa_gpu
                .forward_with_rope_and_cache(&xg, &rope_gpu, t, Some(&mut rc_gpu))
                .unwrap();
            if t == 35 || t == 64 || t == 195 || t == total - 1 {
                assert_slice_close_f32(
                    &yg.tensor.to_vec().unwrap(),
                    yc.tensor.as_slice(),
                    3e-3,
                    &format!("metal_swa_rel_w{window_size}_t{t}"),
                );
            }
        }
    }

    // 2c. BlockSparse KvCache::clone() AFTER num_blocks >= 4 (`len = 260`), then divergent decode.
    {
        let mut qb_a = qc_gpu.clone();
        let mut qb_b = qb_a.clone();
        let tok_a = Var::new(
            Tensor::from_slice_on([1, 1, d_model], &vec![0.15_f32; d_model], &metal).unwrap(),
            false,
        )
        .unwrap();
        let tok_b = Var::new(
            Tensor::from_slice_on([1, 1, d_model], &vec![-0.25_f32; d_model], &metal).unwrap(),
            false,
        )
        .unwrap();
        let ya = gqa_gpu
            .forward_with_rope_and_cache(&tok_a, &rope_gpu, total_quest, Some(&mut qb_a))
            .unwrap();
        let yb = gqa_gpu
            .forward_with_rope_and_cache(&tok_b, &rope_gpu, total_quest, Some(&mut qb_b))
            .unwrap();
        assert_ne!(ya.tensor.to_vec().unwrap(), yb.tensor.to_vec().unwrap());
    }

    if metal_supports_f16().unwrap_or(false) {
        let to_f16_lin = |lin: &Linear<f32, MetalBackend>| {
            let w_f32 = lin.weight.tensor.to_vec().unwrap();
            let sh = lin.weight.tensor.shape().to_vec();
            let w_f16: Vec<F16> = w_f32.iter().map(|&v| F16::from_f64(f64::from(v))).collect();
            Linear {
                weight: Var::new(
                    Tensor::from_slice_on([sh[0], sh[1]], &w_f16, &metal).unwrap(),
                    false,
                )
                .unwrap(),
                bias: None,
            }
        };
        let gqa_f16 = GroupedQueryAttention::<F16, MetalBackend>::from_parts_general(
            to_f16_lin(&gqa_gpu.q_proj),
            to_f16_lin(&gqa_gpu.k_proj),
            to_f16_lin(&gqa_gpu.v_proj),
            to_f16_lin(&gqa_gpu.o_proj),
            None,
            None,
            d_model,
            n_heads,
            n_kv,
            d_head,
        )
        .unwrap();
        let gqa_cpu_no_qk = GroupedQueryAttention::<f32, MoiraiBackend>::from_parts_general(
            Linear {
                weight: gqa_cpu.q_proj.weight.clone(),
                bias: None,
            },
            Linear {
                weight: gqa_cpu.k_proj.weight.clone(),
                bias: None,
            },
            Linear {
                weight: gqa_cpu.v_proj.weight.clone(),
                bias: None,
            },
            Linear {
                weight: gqa_cpu.o_proj.weight.clone(),
                bias: None,
            },
            None,
            None,
            d_model,
            n_heads,
            n_kv,
            d_head,
        )
        .unwrap();
        let rope_f16 = RotaryEmbedding::<F16, MetalBackend>::new(512, d_head, 10_000.0).unwrap();
        let to_f16 =
            |s: &[f32]| -> Vec<F16> { s.iter().map(|&v| F16::from_f64(f64::from(v))).collect() };

        let mut qc16 = KvCache::<F16, MetalBackend>::with_policy(quest_policy);
        let mut qc32 = KvCache::<f32, MoiraiBackend>::with_policy(quest_policy);
        for t in 0..total_quest {
            let slice = &x_quest[t * d_model..(t + 1) * d_model];
            let xc = Var::new(
                Tensor::from_slice_on([1, 1, d_model], slice, &cpu).unwrap(),
                false,
            )
            .unwrap();
            let xg = Var::new(
                Tensor::from_slice_on([1, 1, d_model], &to_f16(slice), &metal).unwrap(),
                false,
            )
            .unwrap();
            let yc = gqa_cpu_no_qk
                .forward_with_rope_and_cache(&xc, &rope_cpu, t, Some(&mut qc32))
                .unwrap();
            let yg = gqa_f16
                .forward_with_rope_cache_and_mask_dispatched(
                    &xg,
                    &rope_f16,
                    t,
                    Some(&mut qc16),
                    None,
                )
                .unwrap();
            if matches!(t, 63 | 64 | 128 | 192 | 256 | 269) {
                let yg_f32: Vec<f32> = yg
                    .tensor
                    .to_vec()
                    .unwrap()
                    .into_iter()
                    .map(|v| v.to_f64() as f32)
                    .collect();
                assert_slice_close_f32(
                    &yg_f32,
                    yc.tensor.as_slice(),
                    3e-2,
                    &format!("metal_f16_quest_step_{t}"),
                );
            }
        }
    }
}

#[test]
fn metal_slice_node_backward_aliasing_zero_overlap_and_embedding_device_f32_and_f16() {
    use coeus_autograd::{embedding_device, Var};
    use eunomia::F16;

    let cpu = MoiraiBackend::new();
    let metal = MetalBackend::default();

    // 1. Overlapping multi-consumer slices over ReshapeNode (zero grad + lazy + non-zero) on Metal f32.
    {
        let x = Var::new(
            Tensor::from_slice_on([6], &[1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0], &metal).unwrap(),
            true,
        )
        .unwrap();
        let r = coeus_autograd::reshape(&x, [2, 3]).unwrap();
        let s_lazy = coeus_autograd::slice(&r, &[(0, 2), (0, 2)]).unwrap();
        let s_zero = coeus_autograd::slice(&r, &[(0, 2), (0, 2)]).unwrap();
        let s_active = coeus_autograd::slice(&r, &[(0, 2), (1, 3)]).unwrap();
        let zero_scale = Var::new(Tensor::zeros_on([2, 2], &metal).unwrap(), false).unwrap();
        let two_scale = Var::new(
            Tensor::from_slice_on([2, 2], &[2.0_f32, 3.0, 4.0, 5.0], &metal).unwrap(),
            false,
        )
        .unwrap();
        let loss = coeus_autograd::sum(
            &coeus_autograd::add(
                &coeus_autograd::mul(&s_zero, &zero_scale).unwrap(),
                &coeus_autograd::mul(&s_active, &two_scale).unwrap(),
            )
            .unwrap(),
        )
        .unwrap();
        loss.backward().unwrap();
        assert!(s_lazy.grad.as_ref().unwrap().is_lazy());
        assert_slice_close_f32(
            &x.grad().unwrap().to_vec().unwrap(),
            &[0.0, 2.0, 3.0, 0.0, 4.0, 5.0],
            1e-5,
            "metal_f32_slice_overlap",
        );

        // Direct SliceNode::backward with shared/aliased grad_out.
        let p = Var::new(
            Tensor::from_slice_on([2, 3], &[1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0], &metal).unwrap(),
            true,
        )
        .unwrap();
        let seed_p =
            Tensor::from_slice_on([2, 3], &[10.0_f32, 20.0, 30.0, 40.0, 50.0, 60.0], &metal)
                .unwrap();
        p.set_grad(seed_p.clone());
        let go_alias = seed_p.slice(&[(0, 2), (1, 3)]);
        let go_keep = go_alias.clone();
        let sliced_var = coeus_autograd::slice(&p, &[(0, 2), (1, 3)]).unwrap();
        sliced_var
            .creator
            .as_ref()
            .unwrap()
            .backward(&go_alias, std::slice::from_ref(&p.grad))
            .unwrap();
        assert_slice_close_f32(
            &p.grad().unwrap().to_vec().unwrap(),
            &[10.0, 40.0, 60.0, 40.0, 100.0, 120.0],
            1e-5,
            "metal_f32_slice_alias_bwd",
        );
        assert_slice_close_f32(
            &go_keep.to_contiguous_on(&metal).unwrap().to_vec().unwrap(),
            &[20.0, 30.0, 50.0, 60.0],
            1e-5,
            "metal_f32_slice_alias_keep",
        );

        // Nested slice-of-slice with non-contiguous transposed grad_out on Metal f32.
        let x_nested = Var::new(
            Tensor::from_slice_on(
                [20],
                &(1..=20).map(|v| v as f32).collect::<Vec<_>>(),
                &metal,
            )
            .unwrap(),
            true,
        )
        .unwrap();
        let r_nested = coeus_autograd::reshape(&x_nested, [4, 5]).unwrap();
        let s1 = coeus_autograd::slice(&r_nested, &[(1, 4), (1, 4)]).unwrap();
        let s2 = coeus_autograd::slice(&s1, &[(1, 3), (0, 2)]).unwrap();
        let s2_t = coeus_autograd::permute(&s2, &[1, 0]).unwrap();
        let seed_t = Tensor::from_slice_on([2, 2], &[1.0_f32, 2.0, 3.0, 4.0], &metal).unwrap();
        s2_t.backward_with_seed(seed_t).unwrap();
        let mut expected_nested = vec![0.0_f32; 20];
        // Rows 2..4, cols 1..3 of [4, 5], transposed seed: (0,0)=1, (0,1)=3, (1,0)=2, (1,1)=4
        expected_nested[2 * 5 + 1] = 1.0;
        expected_nested[2 * 5 + 2] = 3.0;
        expected_nested[3 * 5 + 1] = 2.0;
        expected_nested[3 * 5 + 2] = 4.0;
        assert_slice_close_f32(
            &x_nested.grad().unwrap().to_vec().unwrap(),
            &expected_nested,
            1e-5,
            "metal_f32_nested_slice_permuted_grad",
        );
    }

    // 2. Metal f32 embedding_device with padding_idx + duplicates matches CPU bit-for-bit.
    {
        let w_data = [1.5_f32, -2.5, 3.0, 4.5, -5.0, 6.25, 7.0, 8.5];
        let idx_data = [2_u32, 0, 2, 3, 0, 2];
        let seed_data: Vec<f32> = (0..12).map(|i| (i as f32 + 1.0) * 0.25).collect();

        let wc = Var::new(Tensor::from_slice_on([4, 2], &w_data, &cpu).unwrap(), true).unwrap();
        let wg = Var::new(
            Tensor::from_slice_on([4, 2], &w_data, &metal).unwrap(),
            true,
        )
        .unwrap();
        let ic = Tensor::from_slice_on([2, 3], &idx_data, &cpu).unwrap();
        let ig = Tensor::from_slice_on([2, 3], &idx_data, &metal).unwrap();

        let yc = embedding_device(&wc, &ic, Some(0)).unwrap();
        let yg = embedding_device(&wg, &ig, Some(0)).unwrap();
        assert_eq!(
            yg.tensor
                .to_vec()
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            yc.tensor
                .as_slice()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            "Metal f32 embedding_device forward must match CPU bit-for-bit"
        );
        yc.backward_with_seed(Tensor::from_slice_on([2, 3, 2], &seed_data, &cpu).unwrap())
            .unwrap();
        yg.backward_with_seed(Tensor::from_slice_on([2, 3, 2], &seed_data, &metal).unwrap())
            .unwrap();
        assert_eq!(
            wg.grad()
                .unwrap()
                .to_vec()
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            wc.grad()
                .unwrap()
                .as_slice()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            "Metal f32 embedding_device backward must match CPU bit-for-bit"
        );
    }

    // 3. Repeat SliceNode + embedding_device checks for F16 on Metal when supported.
    if metal_supports_f16().unwrap_or(false) {
        let to_f16 = |s: &[f32]| -> Vec<F16> { s.iter().copied().map(F16::from_f32).collect() };
        let x16 = Var::new(
            Tensor::from_slice_on([6], &to_f16(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]), &metal).unwrap(),
            true,
        )
        .unwrap();
        let r16 = coeus_autograd::reshape(&x16, [2, 3]).unwrap();
        let s_zero = coeus_autograd::slice(&r16, &[(0, 2), (0, 2)]).unwrap();
        let s_active = coeus_autograd::slice(&r16, &[(0, 2), (1, 3)]).unwrap();
        let z16 = Var::new(Tensor::zeros_on([2, 2], &metal).unwrap(), false).unwrap();
        let a16 = Var::new(
            Tensor::from_slice_on([2, 2], &to_f16(&[2.0, 3.0, 4.0, 5.0]), &metal).unwrap(),
            false,
        )
        .unwrap();
        let loss16 = coeus_autograd::sum(
            &coeus_autograd::add(
                &coeus_autograd::mul(&s_zero, &z16).unwrap(),
                &coeus_autograd::mul(&s_active, &a16).unwrap(),
            )
            .unwrap(),
        )
        .unwrap();
        loss16.backward().unwrap();
        let gx16: Vec<f32> = x16
            .grad()
            .unwrap()
            .to_vec()
            .unwrap()
            .into_iter()
            .map(|v| v.to_f32())
            .collect();
        assert_slice_close_f32(
            &gx16,
            &[0.0, 2.0, 3.0, 0.0, 4.0, 5.0],
            1e-3,
            "metal_f16_slice_overlap",
        );

        let w16 = to_f16(&[1.5, -2.5, 3.0, 4.5, -5.0, 6.25, 7.0, 8.5]);
        let idx_data = [2_u32, 0, 2, 3, 0, 2];
        let seed16 = to_f16(&(0..12).map(|i| (i as f32 + 1.0) * 0.25).collect::<Vec<_>>());
        let wc = Var::new(Tensor::from_slice_on([4, 2], &w16, &cpu).unwrap(), true).unwrap();
        let wg = Var::new(Tensor::from_slice_on([4, 2], &w16, &metal).unwrap(), true).unwrap();
        let ic = Tensor::from_slice_on([2, 3], &idx_data, &cpu).unwrap();
        let ig = Tensor::from_slice_on([2, 3], &idx_data, &metal).unwrap();

        let yc = embedding_device(&wc, &ic, Some(0)).unwrap();
        let yg = embedding_device(&wg, &ig, Some(0)).unwrap();
        assert_eq!(
            yg.tensor
                .to_vec()
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            yc.tensor
                .as_slice()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            "Metal F16 embedding_device forward must match CPU bit-for-bit"
        );
        yc.backward_with_seed(Tensor::from_slice_on([2, 3, 2], &seed16, &cpu).unwrap())
            .unwrap();
        yg.backward_with_seed(Tensor::from_slice_on([2, 3, 2], &seed16, &metal).unwrap())
            .unwrap();
        assert_eq!(
            wg.grad()
                .unwrap()
                .to_vec()
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            wc.grad()
                .unwrap()
                .as_slice()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            "Metal F16 embedding_device backward must match CPU bit-for-bit"
        );
    }
}

#[test]
fn metal_speculative_decoding_and_packed_gate_up_match_greedy_exact() {
    use coeus_llm::{
        generate_speculative_with_metrics, generate_with_metrics, GenerationConfig,
        SpeculativeConfig,
    };

    if metal_device_limits().is_err() {
        return;
    }
    let tok = ByteTokenizer;
    let mut cfg = CausalLmConfig::tiny_scratch(tok.vocab_size());
    cfg.max_position_embeddings = 128;
    cfg.num_hidden_layers = 2;

    let mut model = CausalLm::<f32, MetalBackend>::new(cfg.clone(), 42).unwrap();
    let draft_same = model.clone();
    let draft_diff = CausalLm::<f32, MetalBackend>::new(cfg, 77).unwrap();

    let prompt_ids = tok.encode("acoustic impedance Z = rho * c; acoustic impedance");
    let gen_cfg = GenerationConfig {
        max_new_tokens: 16,
        temperature: 0.0,
        repetition_penalty: 1.0,
        ..GenerationConfig::default()
    };
    let spec_cfg = SpeculativeConfig {
        draft_tokens: 4,
        ngram_size: 3,
    };

    let baseline = generate_with_metrics(&model, &prompt_ids, &gen_cfg).unwrap();
    model.pack_inference_weights().unwrap();
    let packed = generate_with_metrics(&model, &prompt_ids, &gen_cfg).unwrap();
    assert_eq!(packed.tokens, baseline.tokens);

    let spec_same = generate_speculative_with_metrics(
        &model,
        Some(&draft_same),
        &prompt_ids,
        &gen_cfg,
        &spec_cfg,
    )
    .unwrap();
    assert_eq!(spec_same.generation.tokens, baseline.tokens);
    assert_eq!(spec_same.draft_accepted, spec_same.draft_proposed);

    let spec_diff = generate_speculative_with_metrics(
        &model,
        Some(&draft_diff),
        &prompt_ids,
        &gen_cfg,
        &spec_cfg,
    )
    .unwrap();
    assert_eq!(
        spec_diff.generation.tokens, baseline.tokens,
        "Metal KV-cache rollback during speculative decoding must stay token-for-token lossless"
    );

    if coeus_metal::metal_supports_f16().unwrap_or(false) {
        let mut model_f16 = model.cast_to_f16_on::<MetalBackend>().unwrap();
        let draft_f16_diff = draft_diff.cast_to_f16_on::<MetalBackend>().unwrap();
        model_f16.pack_inference_weights().unwrap();
        let base_f16 = generate_with_metrics(&model_f16, &prompt_ids, &gen_cfg).unwrap();
        let spec_f16 = generate_speculative_with_metrics(
            &model_f16,
            Some(&draft_f16_diff),
            &prompt_ids,
            &gen_cfg,
            &spec_cfg,
        )
        .unwrap();
        assert_eq!(
            spec_f16.generation.tokens, base_f16.tokens,
            "Metal F16 speculative decoding with KV rollback must stay token-for-token lossless"
        );
    }
}

#[test]
fn metal_q4_and_fused_decode_backend_seam_matches_cpu_f32_and_f16() {
    use coeus_metal::fused_q4::{dequantize_q4_group64_f32, quantize_q4_group64_f32};
    use coeus_ops::ElementwiseOps;
    use eunomia::F16;

    let metal = MetalBackend::default();
    let has_f16 = coeus_metal::metal_supports_f16().unwrap_or(false);

    // 1. try_rms_norm_residual_storage (f32 and F16)
    let rows = 3usize;
    let hidden = 64usize;
    let x: Vec<f32> = (0..rows * hidden)
        .map(|i| ((i % 29) as f32 - 14.0) * 0.1)
        .collect();
    let res: Vec<f32> = (0..rows * hidden)
        .map(|i| ((i % 19) as f32 - 9.0) * 0.15)
        .collect();
    let w: Vec<f32> = (0..hidden).map(|i| 0.8 + (i as f32) * 0.01).collect();
    let mut exp_sum = vec![0.0_f32; rows * hidden];
    let mut exp_norm = vec![0.0_f32; rows * hidden];
    for r in 0..rows {
        let mut sq = 0.0_f64;
        for d in 0..hidden {
            let s = x[r * hidden + d] + res[r * hidden + d];
            exp_sum[r * hidden + d] = s;
            sq += f64::from(s) * f64::from(s);
        }
        let inv = 1.0 / (sq / (hidden as f64) + 1e-6).sqrt();
        for d in 0..hidden {
            exp_norm[r * hidden + d] =
                (f64::from(exp_sum[r * hidden + d]) * inv * f64::from(w[d])) as f32;
        }
    }

    let tx = Tensor::from_slice_on([rows, hidden], &x, &metal).unwrap();
    let tr = Tensor::from_slice_on([rows, hidden], &res, &metal).unwrap();
    let tw = Tensor::from_slice_on([hidden], &w, &metal).unwrap();
    let (s_buf, n_buf) = metal
        .try_rms_norm_residual_storage(tx.storage(), tr.storage(), tw.storage(), rows, hidden, 1e-6)
        .expect("Metal must expose try_rms_norm_residual_storage")
        .unwrap();
    let s_t: Tensor<f32, MetalBackend> =
        Tensor::from_raw_parts(s_buf, coeus_core::Layout::new([rows, hidden].into()));
    let n_t: Tensor<f32, MetalBackend> =
        Tensor::from_raw_parts(n_buf, coeus_core::Layout::new([rows, hidden].into()));
    assert_slice_close_f32(
        &s_t.to_vec().unwrap(),
        &exp_sum,
        1e-5,
        "seam_rms_res_sum_f32",
    );
    assert_slice_close_f32(
        &n_t.to_vec().unwrap(),
        &exp_norm,
        1e-5,
        "seam_rms_res_norm_f32",
    );

    // 2. try_q4_matmul_storage and try_q4_gate_up_swiglu_storage (f32 and F16)
    let m = 4usize;
    let n = 32usize;
    let k = 128usize;
    let a_f32: Vec<f32> = (0..m * k)
        .map(|i| (((i * 37 + 5) % 89) as f32 - 44.0) * 0.02)
        .collect();
    let wg_f32: Vec<f32> = (0..n * k)
        .map(|i| (((i * 53 + 7) % 97) as f32 - 48.0) * 0.015)
        .collect();
    let wu_f32: Vec<f32> = (0..n * k)
        .map(|i| (((i * 71 + 3) % 83) as f32 - 41.0) * 0.015)
        .collect();
    let qg = quantize_q4_group64_f32(&wg_f32, n, k).unwrap();
    let qu = quantize_q4_group64_f32(&wu_f32, n, k).unwrap();
    let dg = dequantize_q4_group64_f32(&qg.q_weights, &qg.scales_biases, n, k).unwrap();
    let du = dequantize_q4_group64_f32(&qu.q_weights, &qu.scales_biases, n, k).unwrap();
    let mut ref_mm = vec![0.0_f32; m * n];
    let mut ref_sw = vec![0.0_f32; m * n];
    for r in 0..m {
        for c in 0..n {
            let mut g_acc = 0.0_f64;
            let mut u_acc = 0.0_f64;
            for kk in 0..k {
                g_acc += f64::from(a_f32[r * k + kk]) * f64::from(dg[c * k + kk]);
                u_acc += f64::from(a_f32[r * k + kk]) * f64::from(du[c * k + kk]);
            }
            ref_mm[r * n + c] = g_acc as f32;
            ref_sw[r * n + c] = ((g_acc / (1.0 + (-g_acc).exp())) * u_acc) as f32;
        }
    }
    let ga = Tensor::from_slice_on([m, k], &a_f32, &metal).unwrap();
    let ggq = Tensor::from_slice_on([qg.q_weights.len()], &qg.q_weights, &metal).unwrap();
    let ggsb = Tensor::from_slice_on([qg.scales_biases.len()], &qg.scales_biases, &metal).unwrap();
    let guq = Tensor::from_slice_on([qu.q_weights.len()], &qu.q_weights, &metal).unwrap();
    let gusb = Tensor::from_slice_on([qu.scales_biases.len()], &qu.scales_biases, &metal).unwrap();

    let mm_buf = metal
        .try_q4_matmul_storage(ga.storage(), ggq.storage(), ggsb.storage(), m, n, k)
        .expect("Metal must expose try_q4_matmul_storage")
        .unwrap();
    let mm_t: Tensor<f32, MetalBackend> =
        Tensor::from_raw_parts(mm_buf, coeus_core::Layout::new([m, n].into()));
    assert_slice_close_f32(&mm_t.to_vec().unwrap(), &ref_mm, 1e-4, "seam_q4_mm_f32");

    let sw_buf = metal
        .try_q4_gate_up_swiglu_storage(
            ga.storage(),
            ggq.storage(),
            ggsb.storage(),
            guq.storage(),
            gusb.storage(),
            m,
            n,
            k,
        )
        .expect("Metal must expose try_q4_gate_up_swiglu_storage")
        .unwrap();
    let sw_t: Tensor<f32, MetalBackend> =
        Tensor::from_raw_parts(sw_buf, coeus_core::Layout::new([m, n].into()));
    assert_slice_close_f32(&sw_t.to_vec().unwrap(), &ref_sw, 1e-4, "seam_q4_swiglu_f32");

    if has_f16 {
        let a_f16: Vec<F16> = a_f32.iter().map(|&v| F16::from_f32(v)).collect();
        let ga16 = Tensor::from_slice_on([m, k], &a_f16, &metal).unwrap();
        let mm16_buf = metal
            .try_q4_matmul_storage(ga16.storage(), ggq.storage(), ggsb.storage(), m, n, k)
            .expect("Metal F16 try_q4_matmul_storage")
            .unwrap();
        let mm16_t: Tensor<F16, MetalBackend> =
            Tensor::from_raw_parts(mm16_buf, coeus_core::Layout::new([m, n].into()));
        let mm16_host: Vec<f32> = mm16_t
            .to_vec()
            .unwrap()
            .into_iter()
            .map(F16::to_f32)
            .collect();
        assert_slice_close_f32(&mm16_host, &ref_mm, 2e-2, "seam_q4_mm_f16");
    }

    // 3. try_flash_decode_multi_query_storage (causal GQA)
    let (batch, n_q, n_kv, d_head, kv_stride, kv_len, seq_q) = (1, 4, 2, 16, 12, 8, 4);
    let q_mq: Vec<f32> = (0..batch * n_q * seq_q * d_head)
        .map(|i| (((i * 13 + 3) % 41) as f32 - 20.0) * 0.05)
        .collect();
    let k_mq: Vec<f32> = (0..batch * n_kv * kv_stride * d_head)
        .map(|i| (((i * 17 + 7) % 37) as f32 - 18.0) * 0.05)
        .collect();
    let v_mq: Vec<f32> = (0..batch * n_kv * kv_stride * d_head)
        .map(|i| (((i * 23 + 1) % 31) as f32 - 15.0) * 0.05)
        .collect();
    let scale = 1.0_f32 / (d_head as f32).sqrt();
    let n_rep = n_q / n_kv;
    let mut ref_mq = vec![0.0_f32; batch * n_q * seq_q * d_head];
    for h in 0..n_q {
        let kvh = h / n_rep;
        for qi in 0..seq_q {
            let max_k = kv_len - seq_q + 1 + qi;
            let q_off = (h * seq_q + qi) * d_head;
            let mut scores = vec![0.0_f64; max_k];
            let mut max_s = f64::NEG_INFINITY;
            for (ki, score) in scores.iter_mut().enumerate().take(max_k) {
                let k_off = (kvh * kv_stride + ki) * d_head;
                let mut dot = 0.0_f64;
                for d in 0..d_head {
                    dot += f64::from(q_mq[q_off + d]) * f64::from(k_mq[k_off + d]);
                }
                let s = dot * f64::from(scale);
                *score = s;
                if s > max_s {
                    max_s = s;
                }
            }
            let mut denom = 0.0_f64;
            for s in &mut scores {
                *s = (*s - max_s).exp();
                denom += *s;
            }
            for d in 0..d_head {
                let mut acc = 0.0_f64;
                for (ki, &w) in scores.iter().enumerate() {
                    acc += (w / denom) * f64::from(v_mq[(kvh * kv_stride + ki) * d_head + d]);
                }
                ref_mq[q_off + d] = acc as f32;
            }
        }
    }
    let gq_mq = Tensor::from_slice_on([batch, n_q, seq_q, d_head], &q_mq, &metal).unwrap();
    let gk_mq = Tensor::from_slice_on([batch, n_kv, kv_stride, d_head], &k_mq, &metal).unwrap();
    let gv_mq = Tensor::from_slice_on([batch, n_kv, kv_stride, d_head], &v_mq, &metal).unwrap();
    let mq_buf = metal
        .try_flash_decode_multi_query_storage(
            gq_mq.storage(),
            gk_mq.storage(),
            gv_mq.storage(),
            coeus_ops::FlashDecodeParams {
                batch,
                n_q,
                n_kv,
                d_head,
                kv_stride,
                kv_len,
                scale,
                window_size: None,
                num_sink_tokens: 0,
            },
            seq_q,
        )
        .expect("Metal must expose try_flash_decode_multi_query_storage")
        .unwrap();
    let mq_t: Tensor<f32, MetalBackend> = Tensor::from_raw_parts(
        mq_buf,
        coeus_core::Layout::new([batch, n_q, seq_q, d_head].into()),
    );
    assert_slice_close_f32(&mq_t.to_vec().unwrap(), &ref_mq, 1e-4, "seam_flash_mq_f32");
}

#[test]
fn metal_q4_fused_lm_parity_speculative_batched_and_zero_steady_cache_misses() {
    use coeus_llm::{
        CausalLm, CausalLmConfig, GenerationConfig, ModelFamily, Q4FusedMetalLm, SpeculativeConfig,
    };

    if !coeus_metal::metal_supports_f16().unwrap_or(false) {
        return;
    }

    for &(qk_norm, tie_word_embeddings) in &[(true, true), (false, false)] {
        let cfg = CausalLmConfig {
            family: ModelFamily::Qwen3,
            vocab_size: 128,
            hidden_size: 64,
            intermediate_size: 128,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 16,
            max_position_embeddings: 256,
            rms_norm_eps: 1e-6,
            rope_theta: 10_000.0,
            rope_scaling: coeus_nn::RopeScaling::None,
            tie_word_embeddings,
            qk_norm,
            attention_bias: false,
            bos_token_id: Some(1),
            eos_token_id: Some(2),
            eos_token_ids: vec![2],
            pad_token_id: None,
            sliding_window: None,
            num_sink_tokens: 0,
            cache_relative_rope: false,
            kv_sparse_top_k: None,
            gradient_checkpointing: false,
        };
        let cpu_model = CausalLm::<f32, MoiraiBackend>::new(cfg, 42).unwrap();
        let q4_model = Q4FusedMetalLm::from_causal_lm(&cpu_model).unwrap();

        let stats = q4_model.weight_stats();
        assert!(
            (stats.bits_per_linear_weight - 4.5).abs() < 1e-6,
            "expected 4.50 bits/weight, got {}",
            stats.bits_per_linear_weight
        );
        assert!(
            (stats.linear_compression_ratio - (32.0 / 9.0)).abs() < 1e-4,
            "expected 3.5556x F16 compression, got {}",
            stats.linear_compression_ratio
        );

        // 1. Multi-chunk prefill logits (> 8 tokens so chunk=8 + tail chunk both run) must match
        //    an identical `CausalLm` with Q4-dequantized weights to F16 precision (proving zero
        //    wiring/layout/RoPE/transpose bugs in Q4FusedMetalLm) AND stay closely correlated with
        //    the unquantized f32 model.
        use coeus_metal::fused_q4::{dequantize_q4_group64_f32, quantize_q4_group64_f32};
        let deq_var = |v: &coeus_autograd::Var<f32, MoiraiBackend>| {
            let shape = v.tensor.shape().to_vec();
            let q = quantize_q4_group64_f32(v.tensor.as_slice(), shape[0], shape[1]).unwrap();
            let d = dequantize_q4_group64_f32(&q.q_weights, &q.scales_biases, shape[0], shape[1])
                .unwrap();
            coeus_autograd::Var::new(
                Tensor::from_slice_on(shape, &d, &MoiraiBackend::new()).unwrap(),
                false,
            )
            .unwrap()
        };
        let mut deq_model = cpu_model.clone();
        for layer in &mut deq_model.layers {
            layer.self_attn.q_proj.weight = deq_var(&layer.self_attn.q_proj.weight);
            layer.self_attn.k_proj.weight = deq_var(&layer.self_attn.k_proj.weight);
            layer.self_attn.v_proj.weight = deq_var(&layer.self_attn.v_proj.weight);
            layer.self_attn.o_proj.weight = deq_var(&layer.self_attn.o_proj.weight);
            if let coeus_llm::MaybeLoraLinear::Base(ref mut l) = layer.mlp.gate_proj {
                l.weight = deq_var(&l.weight);
            }
            if let coeus_llm::MaybeLoraLinear::Base(ref mut l) = layer.mlp.up_proj {
                l.weight = deq_var(&l.weight);
            }
            if let coeus_llm::MaybeLoraLinear::Base(ref mut l) = layer.mlp.down_proj {
                l.weight = deq_var(&l.weight);
            }
        }
        if let Some(ref mut head) = deq_model.lm_head {
            head.weight = deq_var(&head.weight);
        } else {
            // Untie lm_head in the reference copy so embed_tokens stays F16-equivalent while
            // lm_head uses the quantized weights just like Q4FusedMetalLm.
            deq_model.lm_head = Some(coeus_nn::Linear {
                weight: deq_var(&deq_model.embed_tokens.weight),
                bias: None,
            });
            deq_model.config.tie_word_embeddings = false;
        }

        let prompt: Vec<usize> = vec![5, 11, 23, 37, 41, 53, 61, 73, 89, 97, 101];
        let prompt_u32: Vec<u32> = prompt.iter().map(|&x| x as u32).collect();
        let cpu_inp =
            Tensor::from_slice_on([1, prompt.len()], &prompt_u32, &MoiraiBackend::new()).unwrap();
        let deq_logits = deq_model
            .forward_logits_u32(&cpu_inp, 0, None)
            .unwrap()
            .tensor
            .as_slice()
            .to_vec();
        let deq_last = &deq_logits[(prompt.len() - 1) * 128..prompt.len() * 128];
        let q4_last = q4_model.forward_last_logits_f32(&prompt).unwrap();
        assert_eq!(q4_last.len(), 128);
        let max_abs_deq = deq_last.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
        let max_diff = deq_last
            .iter()
            .zip(&q4_last)
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        let dot: f64 = deq_last
            .iter()
            .zip(&q4_last)
            .map(|(&a, &b)| f64::from(a) * f64::from(b))
            .sum();
        let norm_d: f64 = deq_last
            .iter()
            .map(|&a| f64::from(a) * f64::from(a))
            .sum::<f64>()
            .sqrt();
        let norm_q: f64 = q4_last
            .iter()
            .map(|&b| f64::from(b) * f64::from(b))
            .sum::<f64>()
            .sqrt();
        let cos_sim = dot / (norm_d * norm_q).max(1e-12);
        assert!(
            cos_sim > 0.999 && max_diff <= 0.03 * max_abs_deq.max(1.0) && q4_last.iter().all(|v| v.is_finite()),
            "Q4 logits mismatched dequantized CPU ref (qk_norm={qk_norm}, tie={tie_word_embeddings}): cos_sim={cos_sim:.6}, max_diff={max_diff:.6}, max_abs_deq={max_abs_deq:.4}"
        );

        // 2. Single-stream greedy generation vs speculative Q4 generation (must be token-for-token identical)
        //    and verify zero steady-state bind-group misses and zero pool misses.
        let rep_prompt: Vec<usize> = vec![7, 8, 9, 10, 11, 7, 8, 9, 10, 11, 7, 8, 9];
        let gen_cfg = GenerationConfig {
            max_new_tokens: 16,
            temperature: 0.0,
            repetition_penalty: 1.0,
            stop_token_ids: vec![2],
            ..GenerationConfig::default()
        };
        let single = q4_model
            .generate_with_metrics(&rep_prompt, &gen_cfg)
            .unwrap();
        assert!(!single.generation.tokens.is_empty());
        assert_eq!(
            single.telemetry.steady_bind_group_misses, 0,
            "steady-state Q4 decode must have zero bind-group cache misses"
        );
        assert_eq!(
            single.telemetry.decode_storage_pool_misses, 0,
            "steady-state Q4 decode must perform zero temporary storage pool allocations"
        );

        let spec = q4_model
            .generate_speculative_with_metrics(
                &rep_prompt,
                &gen_cfg,
                &SpeculativeConfig {
                    draft_tokens: 4,
                    ngram_size: 3,
                },
            )
            .unwrap();
        assert_eq!(
            spec.speculative.generation.tokens, single.generation.tokens,
            "Q4 speculative decoding must be token-for-token identical to single-stream greedy Q4"
        );

        // 3. Batched lockstep decode (B=4 distinct equal-length prompts) must match single-stream per prompt.
        let p0 = vec![5, 11, 23, 37, 41, 53, 61, 73, 89];
        let p1 = vec![6, 12, 24, 38, 42, 54, 62, 74, 90];
        let p2 = vec![7, 13, 25, 39, 43, 55, 63, 75, 91];
        let p3 = vec![8, 14, 26, 40, 44, 56, 64, 76, 92];
        let expected: Vec<Vec<usize>> = [&p0, &p1, &p2, &p3]
            .iter()
            .map(|p| {
                q4_model
                    .generate_with_metrics(p, &gen_cfg)
                    .unwrap()
                    .generation
                    .tokens
            })
            .collect();
        let batched = q4_model
            .generate_batched_with_metrics(&[&p0, &p1, &p2, &p3], &gen_cfg)
            .unwrap();
        assert_eq!(
            batched.sequences, expected,
            "Q4 batched decode (B=4) must match single-stream greedy per sequence"
        );
        assert_eq!(
            batched.telemetry.steady_bind_group_misses, 0,
            "steady-state batched Q4 decode must have zero bind-group cache misses"
        );
        assert_eq!(
            batched.telemetry.decode_storage_pool_misses, 0,
            "steady-state batched Q4 decode must perform zero temporary pool allocations"
        );

        // 4. Edge-case rejection checks + F16 lm_head mode parity.
        let q4_f16_head = Q4FusedMetalLm::from_causal_lm_with_options(&cpu_model, true).unwrap();
        let f16_head_logits = q4_f16_head.forward_last_logits_f32(&prompt).unwrap();
        assert_eq!(f16_head_logits.len(), 128);
        assert!(f16_head_logits.iter().all(|v| v.is_finite()));

        assert!(q4_model.generate_with_metrics(&[], &gen_cfg).is_err());
        assert!(q4_model.generate_with_metrics(&[999], &gen_cfg).is_err());
        assert!(q4_model
            .generate_batched_with_metrics(&[&p0, &[1, 2, 3]], &gen_cfg)
            .is_err());
        assert!(q4_model
            .generate_batched_with_metrics(&[], &gen_cfg)
            .is_err());
    }
}

#[test]
fn metal_q4_fused_lm_f16_head_parity_sliding_window_and_nongreedy_sampling() {
    use coeus_llm::{
        CausalLm, CausalLmConfig, GenerationConfig, ModelFamily, Q4FusedMetalLm, SpeculativeConfig,
    };
    use coeus_metal::fused_q4::{dequantize_q4_group64_f32, quantize_q4_group64_f32};

    if !coeus_metal::metal_supports_f16().unwrap_or(false) {
        return;
    }

    let cfg = CausalLmConfig {
        family: ModelFamily::Qwen3,
        vocab_size: 128,
        hidden_size: 64,
        intermediate_size: 128,
        num_hidden_layers: 2,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        head_dim: 16,
        max_position_embeddings: 256,
        rms_norm_eps: 1e-6,
        rope_theta: 10_000.0,
        rope_scaling: coeus_nn::RopeScaling::None,
        tie_word_embeddings: true,
        qk_norm: true,
        attention_bias: false,
        bos_token_id: Some(1),
        eos_token_id: Some(2),
        eos_token_ids: vec![2],
        pad_token_id: None,
        sliding_window: Some(6),
        num_sink_tokens: 2,
        cache_relative_rope: false,
        kv_sparse_top_k: None,
        gradient_checkpointing: false,
    };

    let cpu_model = CausalLm::<f32, MoiraiBackend>::new(cfg, 108).unwrap();

    // 1. Numerical parity of `keep_lm_head_f16 = true` against dequantized-layers + F16-head ref.
    let deq_var = |v: &coeus_autograd::Var<f32, MoiraiBackend>| {
        let shape = v.tensor.shape().to_vec();
        let q = quantize_q4_group64_f32(v.tensor.as_slice(), shape[0], shape[1]).unwrap();
        let d =
            dequantize_q4_group64_f32(&q.q_weights, &q.scales_biases, shape[0], shape[1]).unwrap();
        coeus_autograd::Var::new(
            Tensor::from_slice_on(shape, &d, &MoiraiBackend::new()).unwrap(),
            false,
        )
        .unwrap()
    };
    let mut deq_f16_head_ref = cpu_model.clone();
    deq_f16_head_ref.config.sliding_window = None;
    deq_f16_head_ref.config.num_sink_tokens = 0;
    for layer in &mut deq_f16_head_ref.layers {
        layer.self_attn.q_proj.weight = deq_var(&layer.self_attn.q_proj.weight);
        layer.self_attn.k_proj.weight = deq_var(&layer.self_attn.k_proj.weight);
        layer.self_attn.v_proj.weight = deq_var(&layer.self_attn.v_proj.weight);
        layer.self_attn.o_proj.weight = deq_var(&layer.self_attn.o_proj.weight);
        if let coeus_llm::MaybeLoraLinear::Base(ref mut l) = layer.mlp.gate_proj {
            l.weight = deq_var(&l.weight);
        }
        if let coeus_llm::MaybeLoraLinear::Base(ref mut l) = layer.mlp.up_proj {
            l.weight = deq_var(&l.weight);
        }
        if let coeus_llm::MaybeLoraLinear::Base(ref mut l) = layer.mlp.down_proj {
            l.weight = deq_var(&l.weight);
        }
    }
    let mut full_cpu = cpu_model.clone();
    full_cpu.config.sliding_window = None;
    full_cpu.config.num_sink_tokens = 0;
    let q4_f16_head = Q4FusedMetalLm::from_causal_lm_with_options(&full_cpu, true).unwrap();
    let prompt: Vec<usize> = vec![5, 11, 23, 37, 41, 53, 61, 73, 89, 97, 101];
    let prompt_u32: Vec<u32> = prompt.iter().map(|&x| x as u32).collect();
    let cpu_inp =
        Tensor::from_slice_on([1, prompt.len()], &prompt_u32, &MoiraiBackend::new()).unwrap();
    let ref_logits = deq_f16_head_ref
        .forward_logits_u32(&cpu_inp, 0, None)
        .unwrap()
        .tensor
        .as_slice()
        .to_vec();
    let ref_last = &ref_logits[(prompt.len() - 1) * 128..prompt.len() * 128];
    let got_last = q4_f16_head.forward_last_logits_f32(&prompt).unwrap();
    let dot: f64 = ref_last
        .iter()
        .zip(&got_last)
        .map(|(&a, &b)| f64::from(a) * f64::from(b))
        .sum();
    let n_ref: f64 = ref_last
        .iter()
        .map(|&a| f64::from(a) * f64::from(a))
        .sum::<f64>()
        .sqrt();
    let n_got: f64 = got_last
        .iter()
        .map(|&b| f64::from(b) * f64::from(b))
        .sum::<f64>()
        .sqrt();
    let cos_sim = dot / (n_ref * n_got).max(1e-12);
    let max_abs_ref = ref_last.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
    let max_diff = ref_last
        .iter()
        .zip(&got_last)
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        cos_sim > 0.999 && max_diff <= 0.03 * max_abs_ref.max(1.0),
        "keep_lm_head_f16 parity failed: cos_sim={cos_sim:.6}, max_diff={max_diff:.6}, max_abs={max_abs_ref:.4}"
    );

    // 2. SlidingWindow + SinkTokens: single-stream Q4 must match speculative Q4 token-for-token
    //    even across window eviction (prompt len 13 > window 6 + sink 2).
    let q4_swa = Q4FusedMetalLm::from_causal_lm(&cpu_model).unwrap();
    let swa_prompt: Vec<usize> = vec![7, 8, 9, 10, 11, 7, 8, 9, 10, 11, 7, 8, 9];
    let greedy_cfg = GenerationConfig {
        max_new_tokens: 14,
        temperature: 0.0,
        repetition_penalty: 1.0,
        stop_token_ids: vec![2],
        ..GenerationConfig::default()
    };
    let swa_single = q4_swa
        .generate_with_metrics(&swa_prompt, &greedy_cfg)
        .unwrap();
    let swa_spec = q4_swa
        .generate_speculative_with_metrics(
            &swa_prompt,
            &greedy_cfg,
            &SpeculativeConfig {
                draft_tokens: 4,
                ngram_size: 3,
            },
        )
        .unwrap();
    assert_eq!(
        swa_spec.speculative.generation.tokens, swa_single.generation.tokens,
        "Q4 speculative decode with SlidingWindow+Sink must stay token-for-token lossless"
    );

    // 3. Non-greedy sampling (temperature > 0, repetition_penalty > 1.0) determinism + B=3 lane-0 parity.
    let sample_cfg = GenerationConfig {
        max_new_tokens: 12,
        temperature: 0.7,
        top_k: 16,
        top_p: 0.9,
        min_p: 0.05,
        repetition_penalty: 1.15,
        seed: 777,
        stop_token_ids: vec![2],
    };
    let p0 = vec![5, 11, 23, 37, 41, 53, 61, 73, 89];
    let p1 = vec![6, 12, 24, 38, 42, 54, 62, 74, 90];
    let p2 = vec![7, 13, 25, 39, 43, 55, 63, 75, 91];
    let s_run1 = q4_swa.generate_with_metrics(&p0, &sample_cfg).unwrap();
    let s_run2 = q4_swa.generate_with_metrics(&p0, &sample_cfg).unwrap();
    assert_eq!(
        s_run1.generation.tokens, s_run2.generation.tokens,
        "non-greedy Q4 sampling must be deterministic for fixed seed"
    );
    let b_sample = q4_swa
        .generate_batched_with_metrics(&[&p0, &p1, &p2], &sample_cfg)
        .unwrap();
    assert_eq!(
        b_sample.sequences[0], s_run1.generation.tokens,
        "batched non-greedy Q4 lane 0 must match single-stream sampling with identical seed"
    );
    // Non-greedy speculative fallback must match single-stream sampling identically.
    let spec_ng = q4_swa
        .generate_speculative_with_metrics(
            &p0,
            &sample_cfg,
            &SpeculativeConfig {
                draft_tokens: 4,
                ngram_size: 3,
            },
        )
        .unwrap();
    assert_eq!(
        spec_ng.speculative.generation.tokens, s_run1.generation.tokens,
        "non-greedy Q4 speculative fallback must match single-stream sampling"
    );
}

#[test]
fn metal_q8_group64_seam_fused_lm_parity_and_batched_decode() {
    use coeus_llm::{
        CausalLm, CausalLmConfig, GenerationConfig, ModelFamily, Q4FusedMetalLm, QuantScheme,
        SpeculativeConfig,
    };
    use coeus_metal::fused_q4::{dequantize_q8_group64_f32, quantize_q8_group64_f32};
    use coeus_ops::ElementwiseOps as CoeusElementwiseOps;

    if !coeus_metal::metal_supports_f16().unwrap_or(false) {
        return;
    }

    // 1. Verify `try_q8_matmul_storage` and `try_q8_gate_up_swiglu_storage` on MetalBackend.
    let metal = MetalBackend::default();
    let (m, n, k) = (4usize, 64usize, 128usize);
    let a_f32: Vec<f32> = (0..m * k)
        .map(|i| (((i * 31 + 7) % 101) as f32 - 50.0) * 0.02)
        .collect();
    let w_f32: Vec<f32> = (0..n * k)
        .map(|i| (((i * 19 + 3) % 89) as f32 - 44.0) * 0.025)
        .collect();
    let up_f32: Vec<f32> = (0..n * k)
        .map(|i| (((i * 23 + 11) % 83) as f32 - 41.0) * 0.025)
        .collect();
    let q_w = quantize_q8_group64_f32(&w_f32, n, k).unwrap();
    let q_up = quantize_q8_group64_f32(&up_f32, n, k).unwrap();
    let w_deq = dequantize_q8_group64_f32(&q_w.q_weights, &q_w.scales_biases, n, k).unwrap();
    let up_deq = dequantize_q8_group64_f32(&q_up.q_weights, &q_up.scales_biases, n, k).unwrap();

    let a_gpu = Tensor::from_slice_on([m, k], &a_f32, &metal).unwrap();
    let q_w_gpu = Tensor::from_slice_on([q_w.q_weights.len()], &q_w.q_weights, &metal).unwrap();
    let sb_w_gpu =
        Tensor::from_slice_on([q_w.scales_biases.len()], &q_w.scales_biases, &metal).unwrap();
    let q_up_gpu = Tensor::from_slice_on([q_up.q_weights.len()], &q_up.q_weights, &metal).unwrap();
    let sb_up_gpu =
        Tensor::from_slice_on([q_up.scales_biases.len()], &q_up.scales_biases, &metal).unwrap();

    let mm_buf = metal
        .try_q8_matmul_storage(
            a_gpu.storage(),
            q_w_gpu.storage(),
            sb_w_gpu.storage(),
            m,
            n,
            k,
        )
        .expect("MetalBackend must implement try_q8_matmul_storage")
        .unwrap();
    let sw_buf = metal
        .try_q8_gate_up_swiglu_storage(
            a_gpu.storage(),
            q_w_gpu.storage(),
            sb_w_gpu.storage(),
            q_up_gpu.storage(),
            sb_up_gpu.storage(),
            m,
            n,
            k,
        )
        .expect("MetalBackend must implement try_q8_gate_up_swiglu_storage")
        .unwrap();
    let mm_got =
        Tensor::<f32, MetalBackend>::from_raw_parts(mm_buf, coeus_core::Layout::new([m, n].into()))
            .to_vec()
            .unwrap();
    let sw_got =
        Tensor::<f32, MetalBackend>::from_raw_parts(sw_buf, coeus_core::Layout::new([m, n].into()))
            .to_vec()
            .unwrap();
    for row in 0..m {
        for col in 0..n {
            let mut g = 0.0_f64;
            let mut u = 0.0_f64;
            for kk in 0..k {
                let av = f64::from(a_f32[row * k + kk]);
                g += av * f64::from(w_deq[col * k + kk]);
                u += av * f64::from(up_deq[col * k + kk]);
            }
            let sw = (g / (1.0 + (-g).exp())) * u;
            assert!(
                (f64::from(mm_got[row * n + col]) - g).abs() < 2e-3,
                "Q8 matmul mismatch at ({row},{col})"
            );
            assert!(
                (f64::from(sw_got[row * n + col]) - sw).abs() < 2e-3,
                "Q8 swiglu mismatch at ({row},{col})"
            );
        }
    }

    // 2. End-to-end `Q4FusedMetalLm` in `QuantScheme::Q8Group64` vs full-precision CPU CausalLm.
    let cfg = CausalLmConfig {
        family: ModelFamily::Qwen3,
        vocab_size: 128,
        hidden_size: 64,
        intermediate_size: 128,
        num_hidden_layers: 2,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        head_dim: 16,
        max_position_embeddings: 256,
        rms_norm_eps: 1e-6,
        rope_theta: 10_000.0,
        rope_scaling: coeus_nn::RopeScaling::None,
        tie_word_embeddings: true,
        qk_norm: true,
        attention_bias: false,
        bos_token_id: Some(1),
        eos_token_id: Some(2),
        eos_token_ids: vec![2],
        pad_token_id: None,
        sliding_window: None,
        num_sink_tokens: 0,
        cache_relative_rope: false,
        kv_sparse_top_k: None,
        gradient_checkpointing: false,
    };
    let cpu_model = CausalLm::<f32, MoiraiBackend>::new(cfg, 123).unwrap();
    let q8_model =
        Q4FusedMetalLm::from_causal_lm_with_scheme(&cpu_model, QuantScheme::Q8Group64, false)
            .unwrap();
    assert_eq!(q8_model.scheme(), QuantScheme::Q8Group64);
    let stats = q8_model.weight_stats();
    assert!(
        (stats.bits_per_linear_weight - 8.5).abs() < 1e-6,
        "expected 8.50 bpw for Q8Group64, got {}",
        stats.bits_per_linear_weight
    );
    assert!(
        stats.linear_compression_ratio > 1.85 && stats.linear_compression_ratio < 1.92,
        "expected ~1.88x compression vs F16, got {}",
        stats.linear_compression_ratio
    );

    let prompt: Vec<usize> = vec![5, 11, 23, 37, 41, 53, 61, 73, 89, 97];
    let prompt_u32: Vec<u32> = prompt.iter().map(|&x| x as u32).collect();
    let cpu_inp =
        Tensor::from_slice_on([1, prompt.len()], &prompt_u32, &MoiraiBackend::new()).unwrap();
    let ref_logits = cpu_model
        .forward_logits_u32(&cpu_inp, 0, None)
        .unwrap()
        .tensor
        .as_slice()
        .to_vec();
    let ref_last = &ref_logits[(prompt.len() - 1) * 128..prompt.len() * 128];
    let q8_last = q8_model.forward_last_logits_f32(&prompt).unwrap();
    let dot: f64 = ref_last
        .iter()
        .zip(&q8_last)
        .map(|(&a, &b)| f64::from(a) * f64::from(b))
        .sum();
    let n_ref: f64 = ref_last
        .iter()
        .map(|&a| f64::from(a) * f64::from(a))
        .sum::<f64>()
        .sqrt();
    let n_got: f64 = q8_last
        .iter()
        .map(|&b| f64::from(b) * f64::from(b))
        .sum::<f64>()
        .sqrt();
    let cos_sim = dot / (n_ref * n_got).max(1e-12);
    assert!(
        cos_sim > 0.9999,
        "Q8Group64 end-to-end logits must match full-precision CPU to cos_sim > 0.9999, got {cos_sim:.6}"
    );

    // 3. Exact single-stream, speculative, and batched (B=4) parity + zero steady misses.
    let gen_cfg = GenerationConfig {
        max_new_tokens: 12,
        temperature: 0.0,
        repetition_penalty: 1.0,
        stop_token_ids: vec![2],
        ..GenerationConfig::default()
    };
    let single = q8_model.generate_with_metrics(&prompt, &gen_cfg).unwrap();
    assert_eq!(single.telemetry.steady_bind_group_misses, 0);
    assert_eq!(single.telemetry.decode_storage_pool_misses, 0);

    let spec = q8_model
        .generate_speculative_with_metrics(
            &prompt,
            &gen_cfg,
            &SpeculativeConfig {
                draft_tokens: 4,
                ngram_size: 2,
            },
        )
        .unwrap();
    assert_eq!(spec.speculative.generation.tokens, single.generation.tokens);

    let p0 = vec![5, 11, 23, 37, 41, 53, 61, 73, 89];
    let p1 = vec![6, 12, 24, 38, 42, 54, 62, 74, 90];
    let p2 = vec![7, 13, 25, 39, 43, 55, 63, 75, 91];
    let p3 = vec![8, 14, 26, 40, 44, 56, 64, 76, 92];
    let expected: Vec<Vec<usize>> = [&p0, &p1, &p2, &p3]
        .iter()
        .map(|p| {
            q8_model
                .generate_with_metrics(p, &gen_cfg)
                .unwrap()
                .generation
                .tokens
        })
        .collect();
    let batched = q8_model
        .generate_batched_with_metrics(&[&p0, &p1, &p2, &p3], &gen_cfg)
        .unwrap();
    assert_eq!(batched.sequences, expected);
    assert_eq!(batched.telemetry.steady_bind_group_misses, 0);
    assert_eq!(batched.telemetry.decode_storage_pool_misses, 0);
}

#[test]
fn metal_q4_workspace_clear_resize_and_drop_evict_bind_group_cache() {
    use coeus_llm::{
        CausalLm, CausalLmConfig, GenerationConfig, ModelFamily, Q4FusedMetalLm, QuantScheme,
    };

    if !coeus_metal::metal_supports_f16().unwrap_or(false) {
        return;
    }

    coeus_metal::clear_metal_bind_group_cache().unwrap();
    let cfg = CausalLmConfig {
        family: ModelFamily::Qwen3,
        vocab_size: 128,
        hidden_size: 64,
        intermediate_size: 128,
        num_hidden_layers: 2,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        head_dim: 16,
        max_position_embeddings: 256,
        rms_norm_eps: 1e-6,
        rope_theta: 10_000.0,
        rope_scaling: coeus_nn::RopeScaling::None,
        tie_word_embeddings: true,
        qk_norm: true,
        attention_bias: false,
        bos_token_id: Some(1),
        eos_token_id: Some(2),
        eos_token_ids: vec![2],
        pad_token_id: None,
        sliding_window: None,
        num_sink_tokens: 0,
        cache_relative_rope: false,
        kv_sparse_top_k: None,
        gradient_checkpointing: false,
    };
    let cpu_a = CausalLm::<f32, MoiraiBackend>::new(cfg.clone(), 201).unwrap();
    let cpu_b = CausalLm::<f32, MoiraiBackend>::new(cfg, 202).unwrap();

    // Keep an unrelated resident model (`keeper`) hot in BindGroupCache.
    let keeper =
        Q4FusedMetalLm::from_causal_lm_with_scheme(&cpu_a, QuantScheme::Q8Group64, false).unwrap();
    let gen_cfg = GenerationConfig {
        max_new_tokens: 4,
        temperature: 0.0,
        repetition_penalty: 1.0,
        stop_token_ids: vec![2],
        ..GenerationConfig::default()
    };
    let prompt = vec![5, 11, 23, 37];
    let _ = keeper.generate_with_metrics(&prompt, &gen_cfg).unwrap();
    let baseline_entries = coeus_metal::metal_bind_group_cache_stats().unwrap().entries;
    assert!(baseline_entries > 0);

    // Run a transient model: entries grow, clear_workspace evicts them, resize evicts old ones,
    // and dropping the transient model returns entries exactly to `baseline_entries`!
    {
        let transient =
            Q4FusedMetalLm::from_causal_lm_with_scheme(&cpu_b, QuantScheme::Q4Group64, false)
                .unwrap();
        let _ = transient.generate_with_metrics(&prompt, &gen_cfg).unwrap();
        let after_b1 = coeus_metal::metal_bind_group_cache_stats().unwrap().entries;
        assert!(
            after_b1 > baseline_entries,
            "transient B=1 decode must populate BindGroupCache ({after_b1} vs {baseline_entries})"
        );

        transient.clear_workspace();
        let after_clear = coeus_metal::metal_bind_group_cache_stats().unwrap().entries;
        assert_eq!(
            after_clear, baseline_entries,
            "clear_workspace must selectively evict all workspace-bound entries ({after_clear} vs {baseline_entries})"
        );

        // Resize B=1 -> B=4 must evict B=1 workspace entries rather than leaking them.
        let _ = transient.generate_with_metrics(&prompt, &gen_cfg).unwrap();
        let _ = transient
            .generate_batched_with_metrics(&[&prompt, &prompt, &prompt, &prompt], &gen_cfg)
            .unwrap();
        let after_b4 = coeus_metal::metal_bind_group_cache_stats().unwrap().entries;
        assert!(
            after_b4 <= after_b1 + 8,
            "workspace resize B=1 -> B=4 must evict prior workspace entries (b1={after_b1}, b4={after_b4})"
        );
    }

    let after_drop = coeus_metal::metal_bind_group_cache_stats().unwrap().entries;
    assert_eq!(
        after_drop, baseline_entries,
        "dropping Q4FusedMetalLm must evict all of its BindGroupCache entries without touching keeper"
    );

    // Confirm `keeper` stayed 100% hot in BindGroupCache (0 decode misses on next run!).
    let keeper_again = keeper.generate_with_metrics(&prompt, &gen_cfg).unwrap();
    assert_eq!(
        keeper_again.telemetry.decode_bind_group_misses, 0,
        "selective eviction must not disturb unrelated resident model's cached bind groups"
    );
}

#[test]
fn metal_looped_distill_mod_and_grpo_smoke() {
    use coeus_llm::distill::{GrpoConfig, GrpoPrompt, GrpoTrainer, GrpoVerifierKind};
    use coeus_llm::{
        LoopInitStrategy, LoopedCausalLm, LoopedConfig, LoopedDistillSample, LoopedDistillTrainer,
        ModConfig, MolConfig,
    };

    let mut base = CausalLmConfig::tiny_scratch(ByteTokenizer.vocab_size());
    base.num_hidden_layers = 4;
    base.max_position_embeddings = 128;
    let teacher = CausalLm::<f32, MetalBackend>::new(base.clone(), 42).unwrap();
    let cfg = LoopedConfig {
        base,
        prelude_layers: 1,
        core_blocks: 1,
        num_loops: 3,
        coda_layers: 1,
        shared_kv_across_loops: true,
        use_prelude_injection: true,
        log_length_scale_alpha: 0.05,
        rope_table_cap: 64,
        mol: MolConfig {
            enabled: true,
            target_avg_loops: 2.0,
            budget_loss_weight: 0.05,
            exit_threshold: 0.85,
            min_loops: 1,
            ..MolConfig::default()
        },
        mod_cfg: ModConfig {
            enabled: true,
            capacity_ratio: 0.5,
            min_seq_len: 4,
            aux_loss_weight: 0.02,
            ..ModConfig::default()
        },
        moh: None,
        moe: None,
        moe_upcycle: coeus_nn::MoeUpcycleStrategy::ReZeroShared,
    };
    let mut model = LoopedCausalLm::<f32, MetalBackend>::from_causal_lm(
        &teacher,
        cfg,
        LoopInitStrategy::LayerAverage,
        4,
        17,
    )
    .unwrap();
    let sample = LoopedDistillSample {
        input_ids: vec![1, 2, 3, 4, 5, 6, 7, 8],
        target_ids: vec![2, 3, 4, 5, 6, 7, 8, 9],
        assistant_mask: vec![false, false, true, true, true, true, true, true],
        teacher_top_ids: None,
        teacher_top_logprobs: None,
        top_k: 0,
        anchor_top_ids: None,
        anchor_top_logprobs: None,
        anchor_top_k: 0,
    };
    let mut trainer = LoopedDistillTrainer::new(
        &model,
        5e-3,
        0.0,
        1.0,
        1,
        6,
        HybridDistillationConfig {
            ce_weight: 1.0,
            kd_weight: 0.0,
            anchor_kl_weight: 0.0,
            ..HybridDistillationConfig::default()
        },
        0.0,
    )
    .unwrap();
    let m1 = trainer
        .train_step(&mut model, &sample, None, None, None)
        .unwrap();
    assert!(m1.total_loss.is_finite());
    assert!(m1.mod_tokens_skipped_pct > 0.0);
    let mut last_loss = m1.total_loss;
    for _ in 0..5 {
        let m = trainer
            .train_step(&mut model, &sample, None, None, None)
            .unwrap();
        assert!(m.total_loss.is_finite());
        last_loss = m.total_loss;
    }
    assert!(
        last_loss < m1.total_loss,
        "Metal looped distill loss did not decrease: start={} end={last_loss}",
        m1.total_loss
    );

    let mut grpo = GrpoTrainer::new(
        &model,
        GrpoConfig {
            group_size: 2,
            max_new_tokens: 6,
            lr: 1e-4,
            ..GrpoConfig::default()
        },
        99,
    )
    .unwrap();
    let prompt = GrpoPrompt {
        id: "metal_think".to_owned(),
        prompt: "hi".to_owned(),
        domain: "test".to_owned(),
        verifier: GrpoVerifierKind::BalancedThink,
    };
    let (gm, rollouts) = grpo
        .train_step(&mut model, None, &ByteTokenizer, &prompt, &[])
        .unwrap();
    assert_eq!(rollouts.len(), 2);
    assert!(gm.mean_kl.is_finite());
    assert!(gm.policy_loss.is_finite());
}
