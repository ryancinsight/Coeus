//! Live Apple Silicon Metal GPU integration tests for `coeus-llm`.
#![cfg(all(feature = "metal", target_os = "macos"))]
#![expect(
    clippy::unwrap_used,
    reason = "integration test assertions surface failures immediately"
)]

use coeus_autograd::DivergenceKind;
use coeus_core::MoiraiBackend;
use coeus_llm::distill::{
    extract_teacher_topk_logits, DistillationTrainer, HybridDistillationConfig, TrainerConfig,
    TrainingSample,
};
use coeus_llm::{
    generate, ByteTokenizer, CausalLm, CausalLmConfig, ChatRole, ChatTemplate, ChatTurn,
    GenerationConfig, Tokenizer,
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

    struct TempDirGuard(PathBuf);
    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let dir_guard = TempDirGuard(std::env::temp_dir().join(format!(
        "coeus_llm_metal_pipeline_{}_{nanos}",
        std::process::id()
    )));
    let dir = &dir_guard.0;
    let _ = std::fs::remove_dir_all(dir);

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
