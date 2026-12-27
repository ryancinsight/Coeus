#![expect(
    clippy::unwrap_used,
    reason = "test assertions surface failures immediately by design"
)]

use coeus_autograd::DivergenceKind;
use coeus_core::MoiraiBackend;
use coeus_llm::continual::{
    import_antigravity_transcript, import_chatgpt_export, import_claude_export,
    import_gemini_export, import_markdown_log, scrub_secrets_and_pii, verify_conversation_record,
    BenchmarkSuite, ConversationRecord, DomainTag, EvalResult, PromotionDecision, PromotionGate,
    ReplayBuffer, ReplayConfig, SimHashDeduplicator, VerificationStatus,
};
use coeus_llm::distill::{
    extract_teacher_topk_logits, DistillationTrainer, HybridDistillationConfig,
    TeacherExampleRecord, TeacherShardReader, TeacherShardWriter, TrainerConfig, TrainingSample,
};
use coeus_llm::{
    generate, BpeTokenizer, ByteTokenizer, CausalLm, CausalLmConfig, ChatRole, ChatTemplate,
    ChatTurn, GenerationConfig, Tokenizer,
};
use coeus_nn::LoraConfig;
use std::collections::BTreeMap;

#[test]
fn hf_config_bpe_tokenizer_and_assistant_mask() {
    let qwen3_json = r#"{
        "model_type": "qwen3",
        "vocab_size": 151936,
        "hidden_size": 2560,
        "intermediate_size": 9728,
        "num_hidden_layers": 36,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0,
        "max_position_embeddings": 32768
    }"#;
    let cfg = CausalLmConfig::from_hf_json_str(qwen3_json).unwrap();
    assert!(cfg.qk_norm);
    assert!(!cfg.attention_bias);
    assert_eq!(cfg.num_key_value_heads, 8);

    let tok_json = r#"{
        "added_tokens": [
            {"id": 4, "content": "<|im_start|>", "special": true},
            {"id": 5, "content": "<|im_end|>", "special": true}
        ],
        "model": {
            "vocab": {"a": 0, "b": 1, "ab": 2, "c": 3},
            "merges": ["a b"]
        }
    }"#;
    let bpe = BpeTokenizer::from_hf_json_str(tok_json).unwrap();
    assert_eq!(bpe.encode("<|im_start|>abc<|im_end|>"), vec![4, 2, 3, 5]);
    assert_eq!(bpe.eos_token_id(), Some(5));

    let byte_tok = ByteTokenizer;
    let turns = vec![
        ChatTurn {
            role: ChatRole::User,
            content: "hi".to_owned(),
            reasoning: None,
        },
        ChatTurn {
            role: ChatRole::Assistant,
            content: "ok".to_owned(),
            reasoning: None,
        },
    ];
    let enc = ChatTemplate::Plain.encode_conversation(&turns, &byte_tok);
    assert_eq!(enc.input_ids.len(), enc.target_ids.len());
    assert_eq!(enc.input_ids.len(), enc.assistant_mask.len());
    // Ensure prompt tokens are masked (false) and assistant tokens are unmasked (true).
    assert!(enc.assistant_mask.iter().any(|&m| !m));
    assert!(enc.assistant_mask.iter().any(|&m| m));
}

#[test]
fn scratch_distillation_converges_and_saves_adapter() {
    let tok = ByteTokenizer;
    let cfg = CausalLmConfig::tiny_scratch(tok.vocab_size());
    let teacher = CausalLm::<f32, MoiraiBackend>::new(cfg.clone(), 11).unwrap();
    let mut student = CausalLm::<f32, MoiraiBackend>::new(cfg, 22).unwrap();
    student
        .inject_lora(
            &LoraConfig {
                rank: 8,
                alpha: 16.0,
                dropout: 0.0,
                ..LoraConfig::default()
            },
            33,
        )
        .unwrap();

    let turns = vec![
        ChatTurn {
            role: ChatRole::User,
            content: "What is B/A?".to_owned(),
            reasoning: None,
        },
        ChatTurn {
            role: ChatRole::Assistant,
            content: "Nonlinearity parameter in ultrasound.".to_owned(),
            reasoning: None,
        },
    ];
    let enc = ChatTemplate::Plain.encode_conversation(&turns, &tok);
    let (top_ids, top_lps) =
        extract_teacher_topk_logits(&teacher, &enc.input_ids, 16, 2.0).unwrap();

    // Test teacher shard writer/reader round-trip.
    let tmp = std::env::temp_dir().join(format!("coeus_llm_shard_{}.jsonl", std::process::id()));
    let mut writer = TeacherShardWriter::create(&tmp).unwrap();
    writer
        .write_record(&TeacherExampleRecord {
            example_id: "ex0".to_owned(),
            input_ids: enc.input_ids.iter().map(|&x| x as u32).collect(),
            target_ids: enc.target_ids.iter().map(|&x| x as u32).collect(),
            assistant_mask: enc.assistant_mask.clone(),
            temperature: 2.0,
            top_k: 16,
            top_k_ids: top_ids.clone(),
            top_k_logprobs: top_lps.clone(),
            logit_standardized: false,
        })
        .unwrap();
    writer.finish().unwrap();
    let loaded_records = TeacherShardReader::open(&tmp).unwrap().into_records();
    let _ = std::fs::remove_file(&tmp);
    assert_eq!(loaded_records.len(), 1);

    let sample = TrainingSample {
        input_ids: enc.input_ids.clone(),
        target_ids: enc.target_ids,
        assistant_mask: enc.assistant_mask,
        teacher_top_ids: Some(top_ids),
        teacher_top_logprobs: Some(top_lps),
        top_k: 16,
        teacher_temperature: Some(2.0),
        teacher_logit_standardized: Some(false),
    };

    let mut trainer = DistillationTrainer::new(
        &student,
        TrainerConfig {
            learning_rate: 1e-2,
            min_learning_rate: 1e-3,
            warmup_steps: 1,
            total_steps: 12,
            loss: HybridDistillationConfig {
                ce_weight: 0.5,
                kd_weight: 0.5,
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

    let first = trainer
        .train_step(&mut student, std::slice::from_ref(&sample))
        .unwrap();
    let mut last = first.clone();
    for _ in 0..7 {
        last = trainer
            .train_step(&mut student, std::slice::from_ref(&sample))
            .unwrap();
    }
    assert!(
        last.loss < first.loss,
        "expected distillation loss drop: first={}, last={}",
        first.loss,
        last.loss
    );

    // Adapter safetensors save/load round-trip.
    let adapter_path = std::env::temp_dir().join(format!(
        "coeus_llm_adapter_{}.safetensors",
        std::process::id()
    ));
    student.save_trainable_safetensors(&adapter_path).unwrap();
    student.load_trainable_safetensors(&adapter_path).unwrap();
    let _ = std::fs::remove_file(&adapter_path);

    // Greedy generation runs cleanly via KV cache.
    let out = generate(
        &student,
        &enc.input_ids[..8],
        &GenerationConfig {
            max_new_tokens: 6,
            temperature: 0.0,
            ..GenerationConfig::default()
        },
    )
    .unwrap();
    assert_eq!(out.len(), 6);
}

#[test]
fn ingestion_scrubbing_dedup_rustc_verify_and_promotion_gate() {
    let scrubbed =
        scrub_secrets_and_pii("Use key sk-1234567890abcdef123456 and mail me at user@example.org");
    assert!(!scrubbed.contains("sk-1234567890abcdef123456"));
    assert!(!scrubbed.contains("user@example.org"));
    assert!(scrubbed.contains("[REDACTED_SECRET]"));
    assert!(scrubbed.contains("[REDACTED_EMAIL]"));

    let mut dedup = SimHashDeduplicator::new(3);
    assert!(dedup.insert_if_novel("ultrasound acoustic attenuation follows a power law"));
    assert!(!dedup.insert_if_novel("ultrasound acoustic attenuation follows a power law"));
    assert!(dedup.insert_if_novel("rust ownership borrow checker guarantees memory safety"));

    // Real rustc verification: valid snippet passes, broken snippet fails.
    let mut good = ConversationRecord {
        conversation_id: "rust_good".to_owned(),
        source_model: "claude".to_owned(),
        timestamp: None,
        domain_tags: Vec::new(),
        turns: vec![
            ChatTurn {
                role: ChatRole::User,
                content: "Write a Rust function computing acoustic impedance Z = rho * c."
                    .to_owned(),
                reasoning: None,
            },
            ChatTurn {
                role: ChatRole::Assistant,
                content:
                    "```rust\npub fn acoustic_impedance(rho: f64, c: f64) -> f64 { rho * c }\n```"
                        .to_owned(),
                reasoning: None,
            },
        ],
        quality_score: 1.0,
        verification: VerificationStatus::Unverified,
    };
    verify_conversation_record(&mut good, true);
    assert!(matches!(
        good.verification,
        VerificationStatus::Passed { .. }
    ));
    assert!(good.domain_tags.contains(&DomainTag::Ultrasound));
    assert!(good.domain_tags.contains(&DomainTag::Rust));

    let mut bad = good.clone();
    bad.conversation_id = "rust_bad".to_owned();
    bad.turns[1].content = "```rust\npub fn broken(x: i32) -> &'static str { x }\n```".to_owned();
    bad.verification = VerificationStatus::Unverified;
    verify_conversation_record(&mut bad, true);
    assert!(matches!(
        bad.verification,
        VerificationStatus::Failed { .. }
    ));

    // Replay buffer stratification.
    let mut buf = ReplayBuffer::new();
    buf.push(good.clone());
    buf.push(bad); // ignored because Failed
    assert_eq!(buf.len(), 1);
    let sampled = buf.sample_batch(std::slice::from_ref(&good), 2, &ReplayConfig::default());
    assert!(!sampled.is_empty());

    // Multi-format importers.
    let dir = std::env::temp_dir().join(format!("coeus_llm_ingest_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();

    let ag_path = dir.join("transcript.jsonl");
    std::fs::write(
        &ag_path,
        "{\"role\":\"user\",\"content\":\"Hi\"}\n{\"role\":\"assistant\",\"content\":\"Hello from Rust\"}\n",
    )
    .unwrap();
    assert_eq!(import_antigravity_transcript(&ag_path).unwrap().len(), 1);

    let md_path = dir.join("notes.md");
    std::fs::write(
        &md_path,
        "## User\nKZK?\n## Assistant\nParabolic equation.\n",
    )
    .unwrap();
    assert_eq!(import_markdown_log(&md_path).unwrap().len(), 1);

    let claude_path = dir.join("claude.json");
    std::fs::write(
        &claude_path,
        r#"[{"uuid":"c1","chat_messages":[{"sender":"human","text":"Q"},{"sender":"assistant","text":"A"}]}]"#,
    )
    .unwrap();
    assert_eq!(import_claude_export(&claude_path).unwrap().len(), 1);

    let gpt_path = dir.join("chatgpt.json");
    std::fs::write(
        &gpt_path,
        r#"[{"id":"g1","current_node":"n2","mapping":{"n1":{"parent":null,"message":{"author":{"role":"user"},"content":{"parts":["Q"]}}},"n2":{"parent":"n1","message":{"author":{"role":"assistant"},"content":{"parts":["A"]}}}}}]"#,
    )
    .unwrap();
    assert_eq!(import_chatgpt_export(&gpt_path).unwrap().len(), 1);

    let gemini_path = dir.join("gemini.json");
    std::fs::write(
        &gemini_path,
        r#"[{"id":"gm1","contents":[{"role":"user","parts":[{"text":"Q"}]},{"role":"model","parts":[{"text":"A"}]}]}]"#,
    )
    .unwrap();
    assert_eq!(import_gemini_export(&gemini_path).unwrap().len(), 1);

    let _ = std::fs::remove_dir_all(&dir);

    // Promotion gate logic.
    let gate = PromotionGate {
        max_anchor_nll_regression: 0.05,
        min_mean_improvement: 0.01,
    };
    let mut base_nll = BTreeMap::new();
    base_nll.insert(DomainTag::Rust, 2.0);
    base_nll.insert(DomainTag::Ultrasound, 2.5);
    let baseline = EvalResult {
        domain_nll: base_nll,
        domain_ppl: BTreeMap::new(),
        mean_nll: 2.25,
    };

    let mut good_nll = BTreeMap::new();
    good_nll.insert(DomainTag::Rust, 2.01);
    good_nll.insert(DomainTag::Ultrasound, 1.9);
    let good_cand = EvalResult {
        domain_nll: good_nll,
        domain_ppl: BTreeMap::new(),
        mean_nll: 1.955,
    };
    assert!(matches!(
        gate.evaluate(&baseline, &good_cand),
        PromotionDecision::Promote { .. }
    ));

    let mut reg_nll = BTreeMap::new();
    reg_nll.insert(DomainTag::Rust, 2.3); // regressed +0.3 > 0.05
    reg_nll.insert(DomainTag::Ultrasound, 1.5);
    let reg_cand = EvalResult {
        domain_nll: reg_nll,
        domain_ppl: BTreeMap::new(),
        mean_nll: 1.9,
    };
    assert!(matches!(
        gate.evaluate(&baseline, &reg_cand),
        PromotionDecision::Reject { .. }
    ));

    // BenchmarkSuite smoke test on tiny scratch model.
    let mut suite = BenchmarkSuite::default();
    suite.domain_sets.insert(DomainTag::Ultrasound, vec![good]);
    let tok = ByteTokenizer;
    let m = CausalLm::<f32, MoiraiBackend>::new(CausalLmConfig::tiny_scratch(tok.vocab_size()), 5)
        .unwrap();
    let res = suite.evaluate_model(&m, &tok, ChatTemplate::Plain).unwrap();
    assert!(res.mean_nll.is_finite() && res.mean_nll > 0.0);
}

#[test]
fn safetensors_dir_loading_and_kv_cache_greedy_equivalence() {
    let tok = ByteTokenizer;
    let mut cfg = CausalLmConfig::tiny_scratch(tok.vocab_size());
    cfg.tie_word_embeddings = false;
    let model = CausalLm::<f32, MoiraiBackend>::new(cfg.clone(), 77).unwrap();

    // Write config.json + HuggingFace-named model.safetensors.
    let dir = std::env::temp_dir().join(format!("coeus_llm_hf_dir_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let cfg_json = serde_json::json!({
        "model_type": "qwen3",
        "vocab_size": cfg.vocab_size,
        "hidden_size": cfg.hidden_size,
        "intermediate_size": cfg.intermediate_size,
        "num_hidden_layers": cfg.num_hidden_layers,
        "num_attention_heads": cfg.num_attention_heads,
        "num_key_value_heads": cfg.num_key_value_heads,
        "head_dim": cfg.head_dim,
        "rms_norm_eps": cfg.rms_norm_eps,
        "rope_theta": cfg.rope_theta,
        "max_position_embeddings": cfg.max_position_embeddings,
        "tie_word_embeddings": false
    });
    std::fs::write(
        dir.join("config.json"),
        serde_json::to_vec(&cfg_json).unwrap(),
    )
    .unwrap();

    let mut state = coeus_tensor::StateDict::<f32, MoiraiBackend>::new();
    for p in model.trainable_named_parameters() {
        state.insert(p.name, p.var.tensor);
    }
    coeus_tensor::save_safetensors(&state, &dir.join("model.safetensors"), None).unwrap();

    let loaded = CausalLm::<f32, MoiraiBackend>::from_safetensors_dir(&dir).unwrap();
    let _ = std::fs::remove_dir_all(&dir);

    let prompt = tok.encode("USR: ultrasound\nAST: ");
    let inp_i32: Vec<i32> = prompt.iter().map(|&x| x as i32).collect();
    let inp_t = coeus_tensor::Tensor::from_slice([1, inp_i32.len()], &inp_i32).unwrap();
    let orig_logits = model.forward_logits(&inp_t, 0, None).unwrap();
    let load_logits = loaded.forward_logits(&inp_t, 0, None).unwrap();
    for (i, (&a, &b)) in orig_logits
        .tensor
        .as_slice()
        .iter()
        .zip(load_logits.tensor.as_slice().iter())
        .enumerate()
    {
        assert!(
            (a - b).abs() < 1e-5,
            "HF safetensors reload mismatch[{i}]: {a} vs {b}"
        );
    }

    // Verify KV-cached greedy generation matches uncached step-by-step full forward.
    let gen_cached = generate(
        &loaded,
        &prompt,
        &GenerationConfig {
            max_new_tokens: 6,
            temperature: 0.0,
            repetition_penalty: 1.0,
            ..GenerationConfig::default()
        },
    )
    .unwrap();
    let mut seq = prompt.clone();
    let mut gen_uncached = Vec::new();
    let v = loaded.config.vocab_size;
    for _ in 0..gen_cached.len() {
        let s_i32: Vec<i32> = seq.iter().map(|&x| x as i32).collect();
        let t = coeus_tensor::Tensor::from_slice([1, s_i32.len()], &s_i32).unwrap();
        let lg = loaded.forward_logits(&t, 0, None).unwrap();
        let row = &lg.tensor.as_slice()[(seq.len() - 1) * v..seq.len() * v];
        let next = row
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0;
        gen_uncached.push(next);
        seq.push(next);
    }
    assert_eq!(gen_cached, gen_uncached);
}

#[test]
fn gradient_checkpointing_matches_standard_grads() {
    let tok = ByteTokenizer;
    let mut cfg = CausalLmConfig::tiny_scratch(tok.vocab_size());
    cfg.gradient_checkpointing = false;
    let m_std = CausalLm::<f32, MoiraiBackend>::new(cfg.clone(), 55).unwrap();

    cfg.gradient_checkpointing = true;
    let m_ckpt = CausalLm::<f32, MoiraiBackend>::new(cfg, 55).unwrap();

    let turns = vec![
        ChatTurn {
            role: ChatRole::User,
            content: "Rayleigh?".to_owned(),
            reasoning: None,
        },
        ChatTurn {
            role: ChatRole::Assistant,
            content: "Scattering.".to_owned(),
            reasoning: None,
        },
    ];
    let enc = ChatTemplate::Plain.encode_conversation(&turns, &tok);
    let inp_i32: Vec<i32> = enc.input_ids.iter().map(|&x| x as i32).collect();
    let inp_t = coeus_tensor::Tensor::from_slice([1, inp_i32.len()], &inp_i32).unwrap();

    let loss_cfg = HybridDistillationConfig {
        ce_weight: 1.0,
        kd_weight: 0.0,
        anchor_kl_weight: 0.0,
        chunk_tokens: 16,
        ..HybridDistillationConfig::default()
    };

    let h_std = m_std.forward_hidden(&inp_t, 0, None).unwrap();
    let (l_std, g_std) = coeus_llm::distill::chunked_lm_head_distill_loss_and_grad(
        &m_std,
        &h_std,
        &enc.target_ids,
        &enc.assistant_mask,
        None,
        None,
        &loss_cfg,
        1.0,
    )
    .unwrap();
    h_std.backward_with_seed(g_std).unwrap();

    let h_ckpt = m_ckpt.forward_hidden(&inp_t, 0, None).unwrap();
    let (l_ckpt, g_ckpt) = coeus_llm::distill::chunked_lm_head_distill_loss_and_grad(
        &m_ckpt,
        &h_ckpt,
        &enc.target_ids,
        &enc.assistant_mask,
        None,
        None,
        &loss_cfg,
        1.0,
    )
    .unwrap();
    h_ckpt.backward_with_seed(g_ckpt).unwrap();

    assert!((l_std - l_ckpt).abs() < 1e-5, "loss: {l_std} vs {l_ckpt}");
    for (p_s, p_c) in m_std
        .trainable_named_parameters()
        .iter()
        .zip(m_ckpt.trainable_named_parameters().iter())
    {
        let gs = p_s.var.grad().unwrap();
        let gc = p_c.var.grad().unwrap();
        let max_diff = gs
            .as_slice()
            .iter()
            .zip(gc.as_slice().iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_diff < 1e-4,
            "checkpoint grad mismatch on {}: max_diff={max_diff}",
            p_s.name
        );
    }
}

#[test]
fn continual_replay_and_anchor_kl_preserves_task_a() {
    let tok = ByteTokenizer;
    let cfg = CausalLmConfig::tiny_scratch(tok.vocab_size());
    let mut model = CausalLm::<f32, MoiraiBackend>::new(cfg, 88).unwrap();
    model
        .inject_lora(
            &LoraConfig {
                rank: 8,
                alpha: 16.0,
                dropout: 0.0,
                ..LoraConfig::default()
            },
            99,
        )
        .unwrap();

    let task_a = ConversationRecord {
        conversation_id: "rust_a".to_owned(),
        source_model: "claude".to_owned(),
        timestamp: None,
        domain_tags: vec![DomainTag::Rust],
        turns: vec![
            ChatTurn {
                role: ChatRole::User,
                content: "ownership?".to_owned(),
                reasoning: None,
            },
            ChatTurn {
                role: ChatRole::Assistant,
                content: "one owner per value.".to_owned(),
                reasoning: None,
            },
        ],
        quality_score: 1.0,
        verification: VerificationStatus::Passed {
            receipts: vec!["ok".to_owned()],
        },
    };
    let task_b = ConversationRecord {
        conversation_id: "us_b".to_owned(),
        source_model: "gemini".to_owned(),
        timestamp: None,
        domain_tags: vec![DomainTag::Ultrasound],
        turns: vec![
            ChatTurn {
                role: ChatRole::User,
                content: "impedance?".to_owned(),
                reasoning: None,
            },
            ChatTurn {
                role: ChatRole::Assistant,
                content: "Z = rho * c.".to_owned(),
                reasoning: None,
            },
        ],
        quality_score: 1.0,
        verification: VerificationStatus::Passed {
            receipts: vec!["ok".to_owned()],
        },
    };

    let enc_a = ChatTemplate::Plain.encode_conversation(&task_a.turns, &tok);
    let sample_a = TrainingSample::from_encoded(enc_a);

    let mut trainer_a = DistillationTrainer::new(
        &model,
        TrainerConfig {
            learning_rate: 1.5e-2,
            min_learning_rate: 5e-3,
            warmup_steps: 1,
            total_steps: 20,
            loss: HybridDistillationConfig {
                ce_weight: 1.0,
                kd_weight: 0.0,
                anchor_kl_weight: 0.0,
                chunk_tokens: 32,
                ..HybridDistillationConfig::default()
            },
            ..TrainerConfig::default()
        },
    )
    .unwrap();
    for _ in 0..8 {
        trainer_a
            .train_step(&mut model, std::slice::from_ref(&sample_a))
            .unwrap();
    }

    let mut suite = BenchmarkSuite::default();
    suite
        .domain_sets
        .insert(DomainTag::Rust, vec![task_a.clone()]);
    suite
        .domain_sets
        .insert(DomainTag::Ultrasound, vec![task_b.clone()]);
    let after_a = suite
        .evaluate_model(&model, &tok, ChatTemplate::Plain)
        .unwrap();
    let nll_a_before_b = after_a.domain_nll[&DomainTag::Rust];
    let nll_b_before_b = after_a.domain_nll[&DomainTag::Ultrasound];

    // Train Task B with ReplayBuffer (50% Task A replay) + Anchor-KL.
    let mut replay = ReplayBuffer::new();
    replay.push(task_a);
    let mut trainer_b = DistillationTrainer::new(
        &model,
        TrainerConfig {
            learning_rate: 1e-2,
            min_learning_rate: 3e-3,
            warmup_steps: 1,
            total_steps: 20,
            loss: HybridDistillationConfig {
                ce_weight: 1.0,
                kd_weight: 0.0,
                anchor_kl_weight: 0.1,
                chunk_tokens: 32,
                ..HybridDistillationConfig::default()
            },
            ..TrainerConfig::default()
        },
    )
    .unwrap();
    let replay_cfg = ReplayConfig {
        new_ratio: 0.5,
        ..ReplayConfig::default()
    };
    let batch = replay.sample_batch(std::slice::from_ref(&task_b), 2, &replay_cfg);
    let samples_b: Vec<TrainingSample> = batch
        .into_iter()
        .map(|r| {
            TrainingSample::from_encoded(ChatTemplate::Plain.encode_conversation(&r.turns, &tok))
        })
        .collect();
    for _ in 0..8 {
        trainer_b.train_step(&mut model, &samples_b).unwrap();
    }

    let after_b = suite
        .evaluate_model(&model, &tok, ChatTemplate::Plain)
        .unwrap();
    let nll_a_after_b = after_b.domain_nll[&DomainTag::Rust];
    let nll_b_after_b = after_b.domain_nll[&DomainTag::Ultrasound];

    assert!(
        nll_b_after_b < nll_b_before_b,
        "Task B should improve: {nll_b_before_b} -> {nll_b_after_b}"
    );
    assert!(
        nll_a_after_b < nll_a_before_b + 0.5,
        "Task A catastrophically forgotten: {nll_a_before_b} -> {nll_a_after_b}"
    );
}

#[test]
fn full_finetune_grad_accum_scales_lm_head_and_tied_embed_equally() {
    let tok = ByteTokenizer;
    let mut cfg = CausalLmConfig::tiny_scratch(tok.vocab_size());
    cfg.tie_word_embeddings = false;
    let m_single = CausalLm::<f32, MoiraiBackend>::new(cfg.clone(), 123).unwrap();
    let m_accum = CausalLm::<f32, MoiraiBackend>::new(cfg, 123).unwrap();

    let turns = vec![
        ChatTurn {
            role: ChatRole::User,
            content: "q".to_owned(),
            reasoning: None,
        },
        ChatTurn {
            role: ChatRole::Assistant,
            content: "abc".to_owned(),
            reasoning: None,
        },
    ];
    let enc = ChatTemplate::Plain.encode_conversation(&turns, &tok);
    let inp_i32: Vec<i32> = enc.input_ids.iter().map(|&x| x as i32).collect();
    let inp_t = coeus_tensor::Tensor::from_slice([1, inp_i32.len()], &inp_i32).unwrap();
    let loss_cfg = HybridDistillationConfig {
        ce_weight: 1.0,
        kd_weight: 0.0,
        anchor_kl_weight: 0.0,
        chunk_tokens: 4,
        ..HybridDistillationConfig::default()
    };

    // Single batch at scale 1.0.
    let h1 = m_single.forward_hidden(&inp_t, 0, None).unwrap();
    let (_, g1) = coeus_llm::distill::chunked_lm_head_distill_loss_and_grad(
        &m_single,
        &h1,
        &enc.target_ids,
        &enc.assistant_mask,
        None,
        None,
        &loss_cfg,
        1.0,
    )
    .unwrap();
    h1.backward_with_seed(g1).unwrap();

    // Two identical micro-batches at scale 0.5 must produce identical grads on ALL params including lm_head.
    for _ in 0..2 {
        let h2 = m_accum.forward_hidden(&inp_t, 0, None).unwrap();
        let (_, g2) = coeus_llm::distill::chunked_lm_head_distill_loss_and_grad(
            &m_accum,
            &h2,
            &enc.target_ids,
            &enc.assistant_mask,
            None,
            None,
            &loss_cfg,
            0.5,
        )
        .unwrap();
        h2.backward_with_seed(g2).unwrap();
    }

    for (p1, p2) in m_single
        .trainable_named_parameters()
        .iter()
        .zip(m_accum.trainable_named_parameters().iter())
    {
        let g1 = p1.var.grad().unwrap();
        let g2 = p2.var.grad().unwrap();
        let max_diff = g1
            .as_slice()
            .iter()
            .zip(g2.as_slice().iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_diff < 1e-4,
            "grad_accum mismatch on {}: max_diff={max_diff}",
            p1.name
        );
    }
}

#[test]
fn byte_level_bpe_preserves_newlines_and_unicode_and_chatml_masks_trailing_nl() {
    // Build a minimal ByteLevel vocab covering newline ('Ċ'), space ('Ġ'),
    // ASCII letters, and UTF-8 bytes of 'μ' (0xCE = 'Î', 0xBC = '¼').
    let tok_json = r#"{
        "added_tokens": [
            {"id": 10, "content": "<|im_start|>", "special": true},
            {"id": 11, "content": "<|im_end|>", "special": true},
            {"id": 12, "content": "<think>", "special": false},
            {"id": 13, "content": "</think>", "special": false}
        ],
        "model": {
            "vocab": {
                "a": 0, "b": 1, "Ġ": 2, "Ċ": 3, "Ġa": 4,
                "Î": 5, "¼": 6, "m": 7, "u": 8, "s": 9
            },
            "merges": ["Ġ a"]
        }
    }"#;
    let tok = BpeTokenizer::from_hf_json_str(tok_json).unwrap();
    let encoded = tok.encode("<|im_start|>a\n aμm<|im_end|>\n");
    // Expect: <|im_start|>=10, a=0, \n=3, " a"=4, μ=(5,6), m=7, <|im_end|>=11, \n=3
    assert_eq!(encoded, vec![10, 0, 3, 4, 5, 6, 7, 11, 3]);
    assert_eq!(tok.decode(&encoded), "<|im_start|>a\n aμm<|im_end|>\n");

    // Non-special added tokens <think> and </think> are matched atomically.
    assert_eq!(tok.encode("<think>a</think>"), vec![12, 0, 13]);

    // ChatML does NOT prepend BOS and does NOT unmask trailing '\n' after <|im_end|>.
    let turns = vec![
        ChatTurn {
            role: ChatRole::User,
            content: "a".to_owned(),
            reasoning: Some("ignored_user_think".to_owned()),
        },
        ChatTurn {
            role: ChatRole::Assistant,
            content: "b".to_owned(),
            reasoning: None,
        },
    ];
    let enc = ChatTemplate::ChatMl.encode_conversation(&turns, &tok);
    // Last target token is the trailing '\n' after '<|im_end|>' -> MUST be masked false.
    assert_eq!(enc.assistant_mask.last(), Some(&false));
    assert!(!enc.input_ids.contains(&12)); // user reasoning not emitted
}

#[test]
fn hf_llama3_rope_multi_eos_and_rejects_unknown_model_type() {
    let llama3_json = r#"{
        "model_type": "llama",
        "vocab_size": 128256,
        "hidden_size": 4096,
        "intermediate_size": 14336,
        "num_hidden_layers": 32,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "eos_token_id": [128001, 128008, 128009],
        "rope_scaling": {
            "rope_type": "llama3",
            "factor": 8.0,
            "low_freq_factor": 1.0,
            "high_freq_factor": 4.0,
            "original_max_position_embeddings": 8192
        }
    }"#;
    let cfg = CausalLmConfig::from_hf_json_str(llama3_json).unwrap();
    assert_eq!(cfg.eos_token_ids, vec![128001, 128008, 128009]);
    assert!(matches!(
        cfg.rope_scaling,
        coeus_nn::RopeScaling::Llama3 { .. }
    ));
    let roundtrip: CausalLmConfig =
        serde_json::from_str(&serde_json::to_string(&cfg).unwrap()).unwrap();
    assert_eq!(roundtrip.rope_scaling, cfg.rope_scaling);

    let bad_type = r#"{
        "model_type": "unknown_arch",
        "vocab_size": 100,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 1,
        "num_attention_heads": 4
    }"#;
    assert!(CausalLmConfig::from_hf_json_str(bad_type).is_err());
}

#[test]
fn anchor_kl_restores_adapters_on_error_and_merge_clears_lora_active() {
    let tok = ByteTokenizer;
    let mut cfg = CausalLmConfig::tiny_scratch(tok.vocab_size());
    cfg.max_position_embeddings = 8;
    let mut model = CausalLm::<f32, MoiraiBackend>::new(cfg, 41).unwrap();
    model
        .inject_lora(
            &LoraConfig {
                rank: 4,
                alpha: 8.0,
                dropout: 0.0,
                target_modules: vec!["q_proj".to_owned(), "v_proj".to_owned()],
                use_dora: false,
            },
            42,
        )
        .unwrap();
    assert!(model.lora_active);

    // Reject empty target_modules.
    let mut m_empty =
        CausalLm::<f32, MoiraiBackend>::new(CausalLmConfig::tiny_scratch(tok.vocab_size()), 43)
            .unwrap();
    assert!(m_empty
        .inject_lora(
            &LoraConfig {
                target_modules: vec![],
                ..LoraConfig::default()
            },
            44,
        )
        .is_err());

    // Merge unwraps LoRA and clears lora_active.
    model.merge_adapters().unwrap();
    assert!(!model.lora_active);
    assert!(!model.layers[0].has_lora());
}

#[test]
fn promotion_gate_rejects_nan_and_rustc_verifier_blocks_macros_and_scrubs_hardened() {
    let gate = PromotionGate::default();
    let mut base_nll = BTreeMap::new();
    base_nll.insert(DomainTag::Rust, 2.0);
    let baseline = EvalResult {
        domain_nll: base_nll,
        domain_ppl: BTreeMap::new(),
        mean_nll: 2.0,
    };
    let mut nan_nll = BTreeMap::new();
    nan_nll.insert(DomainTag::Rust, f64::NAN);
    let nan_cand = EvalResult {
        domain_nll: nan_nll,
        domain_ppl: BTreeMap::new(),
        mean_nll: f64::NAN,
    };
    assert!(matches!(
        gate.evaluate(&baseline, &nan_cand),
        PromotionDecision::Reject { .. }
    ));

    let empty_base = EvalResult::default();
    assert!(matches!(
        gate.evaluate(&empty_base, &baseline),
        PromotionDecision::Reject { .. }
    ));

    // rustc verifier blocks compile-time file read macros.
    let blocked = coeus_llm::continual::verify_rust_snippet(
        r#"pub const S: &str = include_str!("/etc/passwd");"#,
        "sec_test",
    );
    assert!(blocked.is_err());
    assert!(blocked.unwrap_err().contains("forbidden"));

    // Hardened PII scrubber preserves serde@1.0.210, catches KEY=hf_..., unclosed PEM, and /Users/...
    let text = "serde@1.0.210 TOKEN=hf_1234567890abcdefghijklmnop /Users/alice/secret.rs\n-----BEGIN PRIVATE KEY-----\nabc";
    let scrubbed = scrub_secrets_and_pii(text);
    assert!(scrubbed.contains("serde@1.0.210"));
    assert!(scrubbed.contains("TOKEN=[REDACTED_SECRET]"));
    assert!(scrubbed.contains("/Users/[REDACTED_USER]/secret.rs"));
    assert!(scrubbed.contains("[REDACTED_PRIVATE_KEY]"));
    assert!(!scrubbed.contains("hf_1234567890"));
}

#[test]
fn spaced_forbidden_macros_blocked_and_chunked_teacher_logits_match() {
    let spaced_inc = coeus_llm::continual::verify_rust_snippet(
        r#"pub const S: &str = include_str ! ("/etc/passwd");"#,
        "spaced_inc",
    );
    assert!(spaced_inc.is_err());
    assert!(spaced_inc.unwrap_err().contains("forbidden"));

    let spaced_path =
        coeus_llm::continual::verify_rust_snippet(r#"#[ path = "evil.rs" ] mod m;"#, "spaced_path");
    assert!(spaced_path.is_err());
    assert!(spaced_path.unwrap_err().contains("forbidden"));

    // Comment injection, cfg_attr, r#path, macro_rules!, and br/cr raw strings must be blocked.
    for (label, snippet) in [
        ("comment_inc", "pub const S: &str = include_str/* */!(\"/etc/passwd\");"),
        ("cfg_attr", "#[cfg_attr(all(), path = \"/etc/passwd\")] mod x;"),
        ("raw_path", "#[r#path = \"/etc/passwd\"] mod x;"),
        ("macro_rules", "macro_rules! m { () => {}; }"),
        (
            "raw_byte_bslash",
            "pub const B: &[u8] = br\"\\\"; pub const S: &str = include_str!(\"/etc/passwd\");",
        ),
        (
            "raw_byte_hash",
            "pub const B: &[u8] = br#\"\"\"#; pub const S: &str = include_str!(\"/etc/passwd\");",
        ),
        (
            "raw_c_bslash",
            "pub const C: &core::ffi::CStr = cr\"\\\"; pub const S: &str = include_str!(\"/etc/passwd\");",
        ),
        (
            "raw_c_hash",
            "pub const C: &core::ffi::CStr = cr#\"\"\"#; pub const S: &str = include_str!(\"/etc/passwd\");",
        ),
    ] {
        let res = coeus_llm::continual::verify_rust_snippet(snippet, label);
        assert!(res.is_err(), "expected {label} to be blocked");
        assert!(res.unwrap_err().contains("forbidden"), "unexpected err for {label}");
    }

    // Harmless comment/string mentions and dotenv! must not false-positive.
    let ok_snippet = "// don't use env!\npub fn greeting() -> &'static str { \"include_str!\" }";
    let ok_res = coeus_llm::continual::verify_rust_snippet(ok_snippet, "harmless");
    assert!(ok_res.is_ok(), "harmless snippet blocked: {ok_res:?}");

    let tok = ByteTokenizer;
    let cfg = CausalLmConfig::tiny_scratch(tok.vocab_size());
    let teacher = CausalLm::<f32, MoiraiBackend>::new(cfg, 31).unwrap();
    let ids = tok.encode("del^2 p - (1/c0^2) d^2p/dt^2 = 0");
    let (id_small, lp_small) =
        coeus_llm::distill::extract_teacher_topk_logits_chunked(&teacher, &ids, 8, 2.0, 2).unwrap();
    let (id_large, lp_large) =
        coeus_llm::distill::extract_teacher_topk_logits_chunked(&teacher, &ids, 8, 2.0, 64)
            .unwrap();
    assert_eq!(id_small, id_large);
    for (a, b) in lp_small.iter().zip(lp_large.iter()) {
        assert!((a - b).abs() < 1e-6);
    }
}

#[test]
fn continual_pipeline_promotes_rejects_safely_and_resumes() {
    use coeus_llm::pipeline::{
        load_tokenizer, run_continual_distillation_cycle, split_train_and_benchmark,
        AdapterManifest, ContinualRunConfig,
    };

    struct TempDirGuard(std::path::PathBuf);
    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let dir_guard = TempDirGuard(
        std::env::temp_dir().join(format!("coeus_llm_pipeline_{}_{nanos}", std::process::id())),
    );
    let dir = &dir_guard.0;
    let _ = std::fs::remove_dir_all(dir);
    std::fs::create_dir_all(dir).unwrap();

    // `load_tokenizer(Some(dir_without_tokenizer_json))` must error instead of falling back to ByteTokenizer.
    assert!(load_tokenizer(Some(dir)).is_err());

    let make_rec =
        |id: &str, domain: DomainTag, u: &str, a: &str| coeus_llm::continual::ConversationRecord {
            conversation_id: id.to_owned(),
            source_model: "test".to_owned(),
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

    // Include duplicate `u1` to verify `split_train_and_benchmark` deduplicates before splitting.
    let records = vec![
        make_rec(
            "u1",
            DomainTag::Ultrasound,
            "Define MI.",
            "MI = p_neg / sqrt(f).",
        ),
        make_rec(
            "u1",
            DomainTag::Ultrasound,
            "Define MI.",
            "MI = p_neg / sqrt(f).",
        ),
        make_rec(
            "u2",
            DomainTag::Ultrasound,
            "Define MI.",
            "MI = p_neg / sqrt(f).",
        ),
        make_rec(
            "r1",
            DomainTag::Rust,
            "Fn?",
            "pub fn id(x: i32) -> i32 { x }",
        ),
        make_rec(
            "r2",
            DomainTag::Rust,
            "Fn?",
            "pub fn id(x: i32) -> i32 { x }",
        ),
    ];
    let split = split_train_and_benchmark(&records, 1);
    assert_eq!(split.train.len(), 2);
    assert_eq!(split.benchmark.domain_sets.len(), 2);

    let tok = ByteTokenizer;
    let mut cfg = CausalLmConfig::tiny_scratch(tok.vocab_size());
    cfg.max_position_embeddings = 128;
    let mut model = CausalLm::<f32, MoiraiBackend>::new(cfg.clone(), 91).unwrap();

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
        steps: 3,
        samples_per_step: 2,
        max_seq_len: 128,
        seed: 7,
        resume_adapter: None,
        resume_optimizer: None,
    };

    let out1 = run_continual_distillation_cycle(
        &mut model,
        &split.train,
        &split.benchmark,
        None,
        &tok,
        "scratch",
        &run1_cfg,
    )
    .unwrap();
    assert!(matches!(out1.decision, PromotionDecision::Promote { .. }));
    let promo_adapter = out1.promoted_adapter_path.clone().unwrap();
    let promo_optim = dir.join("promoted/optimizer.safetensors");
    let promo_manifest = dir.join("promoted/manifest.json");
    let promo_adapter_before = std::fs::read(&promo_adapter).unwrap();
    let promo_optim_before = std::fs::read(&promo_optim).unwrap();
    let promo_manifest_before = std::fs::read(&promo_manifest).unwrap();
    let manifest1 = AdapterManifest::load(&out1.manifest_path).unwrap();
    assert!(manifest1.promoted);
    assert_eq!(manifest1.version, 1);
    assert_eq!(manifest1.step, 3);

    // Loading a saved LoRA adapter onto a fresh base model (no prior inject_lora) must succeed.
    let mut fresh = CausalLm::<f32, MoiraiBackend>::new(cfg, 91).unwrap();
    fresh.load_adapter_safetensors(&promo_adapter).unwrap();
    assert!(fresh.lora_active);
    let inp_u32 = coeus_tensor::Tensor::from_slice([1, 4], &[1u32, 2, 3, 4]).unwrap();
    let lg_trained = model.forward_logits_u32(&inp_u32, 0, None).unwrap();
    let lg_fresh = fresh.forward_logits_u32(&inp_u32, 0, None).unwrap();
    for (&a, &b) in lg_trained
        .tensor
        .as_slice()
        .iter()
        .zip(lg_fresh.tensor.as_slice().iter())
    {
        assert!(
            (a - b).abs() < 1e-5,
            "fresh LoRA adapter reload mismatch: {a} vs {b}"
        );
    }

    // Force rejection with an impossibly high min_mean_improvement and verify ALL promoted/ files are untouched.
    let mut reject_cfg = run1_cfg.clone();
    reject_cfg.gate = PromotionGate {
        max_anchor_nll_regression: 0.5,
        min_mean_improvement: 100.0,
    };
    reject_cfg.resume_adapter = Some(promo_adapter.clone());
    reject_cfg.resume_optimizer = Some(promo_optim.clone());
    reject_cfg.steps = 2;

    let out2 = run_continual_distillation_cycle(
        &mut model,
        &split.train,
        &split.benchmark,
        None,
        &tok,
        "scratch",
        &reject_cfg,
    )
    .unwrap();
    assert!(matches!(out2.decision, PromotionDecision::Reject { .. }));
    assert!(out2.promoted_adapter_path.is_none());
    assert_eq!(promo_adapter_before, std::fs::read(&promo_adapter).unwrap());
    assert_eq!(promo_optim_before, std::fs::read(&promo_optim).unwrap());
    assert_eq!(
        promo_manifest_before,
        std::fs::read(&promo_manifest).unwrap()
    );
    let manifest2 = AdapterManifest::load(&out2.manifest_path).unwrap();
    assert!(!manifest2.promoted);
    assert!(!manifest2.rejection_reasons.is_empty());
    assert_eq!(manifest2.step, 5); // 3 resumed + 2 new steps
}

#[test]
fn sequence_packer_does_not_pad_non_teacher_to_max_len() {
    use coeus_llm::distill::SequencePacker;

    let packer = SequencePacker {
        max_seq_len: 40_960,
        pad_token_id: 0,
    };
    let sample = TrainingSample {
        input_ids: vec![10, 11, 12, 13, 14],
        target_ids: vec![11, 12, 13, 14, 15],
        assistant_mask: vec![false, false, true, true, true],
        teacher_top_ids: None,
        teacher_top_logprobs: None,
        top_k: 0,
        teacher_temperature: None,
        teacher_logit_standardized: None,
    };
    let packed = packer.pack(&[sample]);
    assert_eq!(packed.len(), 1);
    assert_eq!(packed[0].input_ids.len(), 5);
    assert_eq!(packed[0].target_ids.len(), 5);
    assert_eq!(packed[0].assistant_mask.len(), 5);
    assert_eq!(packed[0].input_ids, vec![10, 11, 12, 13, 14]);
    assert!(packed[0].teacher_top_ids.is_none());

    // Long sequences still slice cleanly to <= max_seq_len.
    let small_packer = SequencePacker {
        max_seq_len: 3,
        pad_token_id: 0,
    };
    let long_sample = TrainingSample {
        input_ids: vec![1, 2, 3, 4, 5],
        target_ids: vec![2, 3, 4, 5, 6],
        assistant_mask: vec![true, true, true, true, true],
        teacher_top_ids: Some(vec![10, 11, 12, 13, 14, 15, 16, 17, 18, 19]),
        teacher_top_logprobs: Some(vec![-0.1; 10]),
        top_k: 2,
        teacher_temperature: None,
        teacher_logit_standardized: None,
    };
    let sliced = small_packer.pack(&[long_sample]);
    assert_eq!(sliced.len(), 2);
    assert_eq!(sliced[0].input_ids, vec![1, 2, 3]);
    assert_eq!(
        sliced[0].teacher_top_ids.as_deref(),
        Some(&[10, 11, 12, 13, 14, 15][..])
    );
    assert_eq!(sliced[1].input_ids, vec![4, 5]);
    assert_eq!(
        sliced[1].teacher_top_ids.as_deref(),
        Some(&[16, 17, 18, 19][..])
    );
}

#[test]
fn continual_pipeline_excludes_benchmark_ids_from_teacher_cache() {
    use coeus_llm::pipeline::{run_continual_distillation_cycle, ContinualRunConfig};

    struct TempDirGuard(std::path::PathBuf);
    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let dir_guard = TempDirGuard(std::env::temp_dir().join(format!(
        "coeus_llm_leak_guard_{}_{nanos}",
        std::process::id()
    )));
    std::fs::create_dir_all(&dir_guard.0).unwrap();

    let tok = ByteTokenizer;
    let mut cfg = CausalLmConfig::tiny_scratch(tok.vocab_size());
    cfg.max_position_embeddings = 128;
    let mut model = CausalLm::<f32, MoiraiBackend>::new(cfg, 17).unwrap();

    let make_rec = |id: &str, u: &str, a: &str| ConversationRecord {
        conversation_id: id.to_owned(),
        source_model: "test".to_owned(),
        timestamp: None,
        domain_tags: vec![DomainTag::Rust],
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
        verification: VerificationStatus::Unverified,
    };

    let bench_rec = make_rec("eval_only_id", "Q eval", "A eval");
    let train_rec = make_rec("train_only_id", "Q train", "A train");
    let mut suite = BenchmarkSuite::default();
    suite
        .domain_sets
        .insert(DomainTag::Rust, vec![bench_rec.clone()]);
    let mut replay = ReplayBuffer::new();
    replay.push(train_rec.clone());

    let to_teacher = |rec: &ConversationRecord| {
        let enc = ChatTemplate::Plain.encode_conversation(&rec.turns, &tok);
        let (ids, lps) = extract_teacher_topk_logits(&model, &enc.input_ids, 4, 2.0).unwrap();
        TeacherExampleRecord {
            example_id: rec.conversation_id.clone(),
            input_ids: enc.input_ids.iter().map(|&x| x as u32).collect(),
            target_ids: enc.target_ids.iter().map(|&x| x as u32).collect(),
            assistant_mask: enc.assistant_mask,
            temperature: 2.0,
            top_k: 4,
            top_k_ids: ids,
            top_k_logprobs: lps,
            logit_standardized: false,
        }
    };

    let bench_teacher = to_teacher(&bench_rec);
    let train_teacher = to_teacher(&train_rec);
    let leaked_only = vec![bench_teacher.clone()];
    let run_cfg = ContinualRunConfig {
        output_dir: dir_guard.0.clone(),
        template: ChatTemplate::Plain,
        lora: Some(LoraConfig {
            rank: 4,
            alpha: 8.0,
            dropout: 0.0,
            ..LoraConfig::default()
        }),
        trainer: TrainerConfig {
            learning_rate: 1e-3,
            min_learning_rate: 1e-3,
            warmup_steps: 1,
            total_steps: 2,
            loss: HybridDistillationConfig {
                ce_weight: 0.5,
                kd_weight: 0.5,
                anchor_kl_weight: 0.0,
                chunk_tokens: 32,
                ..HybridDistillationConfig::default()
            },
            ..TrainerConfig::default()
        },
        gate: PromotionGate {
            max_anchor_nll_regression: 10.0,
            min_mean_improvement: -10.0,
        },
        steps: 1,
        samples_per_step: 1,
        max_seq_len: 128,
        seed: 3,
        resume_adapter: None,
        resume_optimizer: None,
    };

    // Only benchmark teacher record -> MUST be rejected as empty after leakage filtering.
    let err = run_continual_distillation_cycle(
        &mut model,
        &replay,
        &suite,
        Some(&leaked_only),
        &tok,
        "scratch",
        &run_cfg,
    )
    .unwrap_err();
    assert!(
        err.contains("non-benchmark"),
        "expected non-benchmark leakage error, got: {err}"
    );

    // Mixed benchmark + train teacher records -> succeeds cleanly using train_only_id.
    let mixed = vec![bench_teacher, train_teacher];
    let out = run_continual_distillation_cycle(
        &mut model,
        &replay,
        &suite,
        Some(&mixed),
        &tok,
        "scratch",
        &run_cfg,
    )
    .unwrap();
    assert_eq!(out.metrics.len(), 1);
}

#[test]
fn antigravity_and_gemini_cli_real_transcript_schemas_and_dir_discovery() {
    struct TempDirGuard(std::path::PathBuf);
    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let dir_guard = TempDirGuard(std::env::temp_dir().join(format!(
        "coeus_llm_real_ingest_{}_{nanos}",
        std::process::id()
    )));
    let root = &dir_guard.0;

    // 1. Real Antigravity transcript layout: <uuid>/.system_generated/logs/transcript.jsonl
    let ag_dir = root.join("conv-uuid-1234/.system_generated/logs");
    std::fs::create_dir_all(&ag_dir).unwrap();
    let ag_file = ag_dir.join("transcript.jsonl");
    let ag_lines = [
        serde_json::json!({
            "type": "SYSTEM_MESSAGE",
            "content": "internal system event"
        }),
        serde_json::json!({
            "type": "USER_INPUT",
            "created_at": "2026-12-01T10:00:00Z",
            "content": "<USER_REQUEST>\nCompute Z = rho * c\n</USER_REQUEST>\n<ADDITIONAL_METADATA>\nCurrent time: 2026\n</ADDITIONAL_METADATA>"
        }),
        serde_json::json!({
            "type": "CHECKPOINT",
            "content": "checkpoint blob"
        }),
        serde_json::json!({
            "type": "GENERIC",
            "content": "tool dump"
        }),
        serde_json::json!({
            "type": "PLANNER_RESPONSE",
            "model": "gemini-3-pro",
            "thinking": "Multiply density by sound speed.",
            "content": "For water, Z = 1000 * 1500 = 1.5 MRayl."
        }),
    ]
    .iter()
    .map(|v| serde_json::to_string(v).unwrap())
    .collect::<Vec<_>>()
    .join("\n");
    std::fs::write(&ag_file, ag_lines).unwrap();

    // 2. Real Gemini CLI session layout: chats/session-2026.jsonl
    let gc_dir = root.join("project-hash/chats");
    std::fs::create_dir_all(&gc_dir).unwrap();
    let gc_file = gc_dir.join("session-2026.jsonl");
    let gc_lines = [
        serde_json::json!({
            "sessionId": "s1",
            "kind": "main",
            "startTime": "2026-12-02T00:00:00Z"
        }),
        serde_json::json!({
            "type": "user",
            "timestamp": "2026-12-02T00:01:00Z",
            "content": [{"text": "Explain Rust lifetimes."}]
        }),
        serde_json::json!({
            "$set": {"summary": "lifetimes"}
        }),
        serde_json::json!({
            "type": "gemini",
            "model": "gemini-2.5-pro",
            "thoughts": [
                {"subject": "Scope", "description": "References cannot outlive owners."}
            ],
            "content": "Lifetimes ensure references remain valid."
        }),
    ]
    .iter()
    .map(|v| serde_json::to_string(v).unwrap())
    .collect::<Vec<_>>()
    .join("\n");
    std::fs::write(&gc_file, gc_lines).unwrap();

    // Recursive discovery on root returns both distinct records.
    let recs = import_antigravity_transcript(root).unwrap();
    assert_eq!(recs.len(), 2);

    let ag_rec = recs
        .iter()
        .find(|r| r.conversation_id == "conv-uuid-1234")
        .expect("missing Antigravity UUID conversation");
    assert_eq!(ag_rec.source_model, "gemini-3-pro");
    assert_eq!(ag_rec.turns.len(), 2);
    assert_eq!(ag_rec.turns[0].role, ChatRole::User);
    assert_eq!(ag_rec.turns[0].content, "Compute Z = rho * c");
    assert!(!ag_rec.turns[0].content.contains("USER_REQUEST"));
    assert!(!ag_rec.turns[0].content.contains("ADDITIONAL_METADATA"));
    assert_eq!(ag_rec.turns[1].role, ChatRole::Assistant);
    assert_eq!(
        ag_rec.turns[1].reasoning.as_deref(),
        Some("Multiply density by sound speed.")
    );
    assert_eq!(
        ag_rec.turns[1].content,
        "For water, Z = 1000 * 1500 = 1.5 MRayl."
    );

    let gc_rec = recs
        .iter()
        .find(|r| r.conversation_id == "project-hash/chats/session-2026")
        .expect("missing Gemini CLI session conversation");
    assert_eq!(gc_rec.source_model, "gemini-2.5-pro");
    assert_eq!(gc_rec.turns.len(), 2);
    assert_eq!(gc_rec.turns[0].role, ChatRole::User);
    assert_eq!(gc_rec.turns[0].content, "Explain Rust lifetimes.");
    assert_eq!(gc_rec.turns[1].role, ChatRole::Assistant);
    assert_eq!(
        gc_rec.turns[1].reasoning.as_deref(),
        Some("Scope: References cannot outlive owners.")
    );
    assert_eq!(
        gc_rec.turns[1].content,
        "Lifetimes ensure references remain valid."
    );
}

#[test]
fn code_bpe_merges_rust_tokens_contractions_digits_and_endoftext() {
    let tok_json = r#"{
        "added_tokens": [
            {"id": 30, "content": "<|endoftext|>", "special": true}
        ],
        "model": {
            "vocab": {
                "Ġ": 0, "Ċ": 1, ":": 2, "::": 3, "-": 4, ">": 5, "->": 6, "Ġ->": 7,
                "f": 8, "n": 9, "fn": 10, "Ġfn": 11,
                "d": 12, "o": 13, "don": 14, "'": 15, "t": 16, "'t": 17,
                "1": 18, "2": 19, "3": 20, "4": 21, "5": 22,
                "123": 23, "45": 24,
                "x": 25, "y": 26
            },
            "merges": [
                ": :",
                "- >",
                "Ġ ->",
                "f n",
                "Ġ fn",
                "d o",
                "do n",
                "' t",
                "1 2",
                "12 3",
                "4 5"
            ]
        }
    }"#;
    let tok = BpeTokenizer::from_hf_json_str(tok_json).unwrap();
    assert_eq!(tok.eos_token_id(), Some(30));
    assert_eq!(tok.bos_token_id(), None);

    let ids = tok.encode("x::y -> fn don't 12345");
    // Expect: x=25, ::=3, y=26, " ->"=7, " fn"=11, don=14, "'t"=17, 123=23, 45=24 (with " " before don and 123)
    assert!(ids.contains(&3), "expected merged '::' in {ids:?}");
    assert!(ids.contains(&7), "expected merged ' ->' in {ids:?}");
    assert!(ids.contains(&11), "expected merged ' fn' in {ids:?}");
    assert!(
        ids.contains(&17),
        "expected split contraction \"'t\" in {ids:?}"
    );
    assert!(ids.contains(&23), "expected 3-digit chunk '123' in {ids:?}");
    assert!(
        ids.contains(&24),
        "expected trailing 2-digit chunk '45' in {ids:?}"
    );
    assert_eq!(tok.decode(&ids), "x::y -> fn don't 12345");
}

#[test]
fn review_regressions_wrappers_session_ids_eos_precedence_and_whitespace() {
    struct TempDirGuard(std::path::PathBuf);
    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let dir_guard = TempDirGuard(std::env::temp_dir().join(format!(
        "coeus_llm_review_reg_{}_{nanos}",
        std::process::id()
    )));
    let root = &dir_guard.0;

    // 1. Quoted/literal <USER_REQUEST> and unclosed <ADDITIONAL_METADATA> must NOT corrupt or truncate.
    let single_file = root.join("tricky_transcript.jsonl");
    std::fs::create_dir_all(root).unwrap();
    let tricky_user_1 = "Please explain literal <USER_REQUEST>tags</USER_REQUEST> in XML.";
    let tricky_user_2 = "<USER_REQUEST>\nHere is a code block:\n```\n</USER_REQUEST>\n<ADDITIONAL_METADATA>\nkept inside fence\n```\nAnd an unclosed <ADDITIONAL_METADATA> mention stays intact.\n</USER_REQUEST>\n<ADDITIONAL_METADATA>\ntrailer removed\n</ADDITIONAL_METADATA>";
    let lines = [
        serde_json::json!({"type": "USER_INPUT", "content": tricky_user_1}),
        serde_json::json!({"type": "PLANNER_RESPONSE", "content": "They wrap prompts."}),
        serde_json::json!({"type": "USER_INPUT", "content": tricky_user_2}),
        serde_json::json!({"type": "PLANNER_RESPONSE", "content": "Handled safely."}),
    ]
    .iter()
    .map(|v| serde_json::to_string(v).unwrap())
    .collect::<Vec<_>>()
    .join("\n");
    std::fs::write(&single_file, lines).unwrap();

    let tricky_recs = import_antigravity_transcript(&single_file).unwrap();
    assert_eq!(tricky_recs.len(), 1);
    assert_eq!(tricky_recs[0].turns[0].content, tricky_user_1);
    let unwrapped_2 = &tricky_recs[0].turns[2].content;
    assert!(
        unwrapped_2.contains("</USER_REQUEST>"),
        "fenced closing tag lost: {unwrapped_2}"
    );
    assert!(
        unwrapped_2.contains("kept inside fence"),
        "fenced metadata lost: {unwrapped_2}"
    );
    assert!(
        unwrapped_2.contains("unclosed <ADDITIONAL_METADATA> mention stays intact."),
        "unclosed metadata truncated message: {unwrapped_2}"
    );
    assert!(
        !unwrapped_2.contains("trailer removed"),
        "outer metadata trailer should be stripped: {unwrapped_2}"
    );

    // 2. Two distinct proj1/chats/session-2026.jsonl and proj2/chats/session-2026.jsonl get distinct IDs.
    let multi_root = root.join("multi");
    let p1 = multi_root.join("proj1/chats");
    let p2 = multi_root.join("proj2/chats");
    std::fs::create_dir_all(&p1).unwrap();
    std::fs::create_dir_all(&p2).unwrap();
    let sess = serde_json::json!({"type": "user", "content": [{"text": "Hi"}]}).to_string();
    let sess_reply = serde_json::json!({"type": "gemini", "content": "Hello"}).to_string();
    let body = format!("{sess}\n{sess_reply}\n");
    std::fs::write(p1.join("session-2026.jsonl"), &body).unwrap();
    std::fs::write(p2.join("session-2026.jsonl"), &body).unwrap();
    let multi_recs = import_antigravity_transcript(&multi_root).unwrap();
    assert_eq!(multi_recs.len(), 2);
    assert_ne!(multi_recs[0].conversation_id, multi_recs[1].conversation_id);
    assert!(multi_recs
        .iter()
        .any(|r| r.conversation_id == "proj1/chats/session-2026"));
    assert!(multi_recs
        .iter()
        .any(|r| r.conversation_id == "proj2/chats/session-2026"));

    // 3. <|endoftext|> sets eos_token_id (above </s>/<eos>, below <|im_end|>) and NOT bos_token_id.
    let eot_vs_s = r#"{
        "added_tokens": [
            {"id": 2, "content": "</s>", "special": true},
            {"id": 3, "content": "<eos>", "special": true},
            {"id": 50256, "content": "<|endoftext|>", "special": true}
        ],
        "model": {"vocab": {"a": 0}, "merges": []}
    }"#;
    let tok_eot = BpeTokenizer::from_hf_json_str(eot_vs_s).unwrap();
    assert_eq!(tok_eot.eos_token_id(), Some(50256));
    assert_eq!(tok_eot.bos_token_id(), None);

    let im_end_vs_eot = r#"{
        "added_tokens": [
            {"id": 151643, "content": "<|endoftext|>", "special": true},
            {"id": 151645, "content": "<|im_end|>", "special": true}
        ],
        "model": {"vocab": {"a": 0}, "merges": []}
    }"#;
    let tok_qwen = BpeTokenizer::from_hf_json_str(im_end_vs_eot).unwrap();
    assert_eq!(tok_qwen.eos_token_id(), Some(151645));
    assert_eq!(tok_qwen.bos_token_id(), None);

    // 4. Whitespace pre-tokenization: "\t foo" -> ["\t", " foo"] and "a  \tb" -> ["a", "  ", "\t", "b"].
    let ws_json = r#"{
        "model": {
            "vocab": {
                "Ġ": 0, "Ċ": 1, "ĉ": 2, "a": 3, "b": 4, "f": 5, "o": 6,
                "foo": 7, "Ġfoo": 8, "ĠĠ": 9
            },
            "merges": ["f o", "fo o", "Ġ foo", "Ġ Ġ"]
        }
    }"#;
    let ws_tok = BpeTokenizer::from_hf_json_str(ws_json).unwrap();
    assert_eq!(ws_tok.encode("\t foo"), vec![2, 8]);
    assert_eq!(ws_tok.encode("a  \tb"), vec![3, 9, 2, 4]);
    assert_eq!(ws_tok.decode(&ws_tok.encode("\t foo")), "\t foo");
    assert_eq!(ws_tok.decode(&ws_tok.encode("a  \tb")), "a  \tb");
}

#[test]
fn compute_dataset_perplexity_with_limits_truncates_and_chunks() {
    let tok = ByteTokenizer;
    let mut cfg = CausalLmConfig::tiny_scratch(tok.vocab_size());
    cfg.max_position_embeddings = 64;
    let model = CausalLm::<f32, MoiraiBackend>::new(cfg, 55).unwrap();
    let rec = ConversationRecord {
        conversation_id: "long_eval".to_owned(),
        source_model: "test".to_owned(),
        timestamp: None,
        domain_tags: vec![DomainTag::Physics],
        turns: vec![
            ChatTurn {
                role: ChatRole::User,
                content: "Explain.".to_owned(),
                reasoning: None,
            },
            ChatTurn {
                role: ChatRole::Assistant,
                content: "A".repeat(200),
                reasoning: None,
            },
        ],
        quality_score: 1.0,
        verification: VerificationStatus::Unverified,
    };
    let (nll, ppl) = coeus_llm::continual::compute_dataset_perplexity_with_limits(
        &model,
        &[rec],
        &tok,
        ChatTemplate::Plain,
        24,
        8,
    )
    .unwrap();
    assert!(
        nll.is_finite() && nll > 0.0,
        "expected finite nll, got {nll}"
    );
    assert!(
        ppl.is_finite() && ppl >= 1.0,
        "expected finite ppl, got {ppl}"
    );
}

#[test]
fn direct_from_state_dict_and_inference_match_load_hf_state_dict() {
    let tok = ByteTokenizer;
    let mut cfg = CausalLmConfig::tiny_scratch(tok.vocab_size());
    cfg.tie_word_embeddings = false;
    cfg.attention_bias = true;
    cfg.qk_norm = true;
    cfg.max_position_embeddings = 32;
    let src = CausalLm::<f32, MoiraiBackend>::new(cfg.clone(), 71).unwrap();
    let mut state = coeus_tensor::StateDict::new();
    for p in src.trainable_named_parameters() {
        state.insert(p.name, p.var.tensor);
    }

    let tmp_dir =
        std::env::temp_dir().join(format!("coeus_llm_direct_load_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).unwrap();
    coeus_tensor::save_safetensors(&state, &tmp_dir.join("model.safetensors"), None).unwrap();
    let cfg_json = serde_json::json!({
        "model_type": "qwen3",
        "architectures": ["Qwen3ForCausalLM"],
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
        "attention_bias": cfg.attention_bias,
        "tie_word_embeddings": cfg.tie_word_embeddings
    });
    std::fs::write(tmp_dir.join("config.json"), cfg_json.to_string()).unwrap();

    let infer_model =
        CausalLm::<f32, MoiraiBackend>::from_safetensors_dir_inference(&tmp_dir).unwrap();
    let train_model = CausalLm::<f32, MoiraiBackend>::from_safetensors_dir(&tmp_dir).unwrap();
    assert!(infer_model.embed_tokens.weight.grad.is_none());
    assert!(train_model.embed_tokens.weight.grad.is_some());

    let ids = coeus_tensor::Tensor::from_slice([1, 5], &[1u32, 7, 13, 19, 25]).unwrap();
    let ref_logits = src.forward_logits_u32(&ids, 0, None).unwrap();
    let inf_logits = infer_model.forward_logits_u32(&ids, 0, None).unwrap();
    let trn_logits = train_model.forward_logits_u32(&ids, 0, None).unwrap();
    for (&r, (&i, &t)) in ref_logits.tensor.as_slice().iter().zip(
        inf_logits
            .tensor
            .as_slice()
            .iter()
            .zip(trn_logits.tensor.as_slice().iter()),
    ) {
        assert!((r - i).abs() < 1e-6);
        assert!((r - t).abs() < 1e-6);
    }
    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn chunked_active_pregather_sequential_loss_matches_dense_unchunked_grads() {
    let tok = ByteTokenizer;
    let mut cfg = CausalLmConfig::tiny_scratch(tok.vocab_size());
    cfg.max_position_embeddings = 32;
    let model = CausalLm::<f32, MoiraiBackend>::new(cfg, 88).unwrap();
    let teacher = CausalLm::<f32, MoiraiBackend>::new(model.config.clone(), 89).unwrap();

    let ids = vec![1usize, 5, 10, 15, 20, 25, 30, 35, 40, 45];
    let targets = vec![5usize, 10, 15, 20, 25, 30, 35, 40, 45, 50];
    // Leading masked prompt chunk, scattered active tokens, trailing masked token.
    let mask = vec![
        false, false, false, false, true, true, false, true, true, false,
    ];
    let k = 8usize;
    let temp = 2.0_f64;
    let (t_ids, t_lps) = extract_teacher_topk_logits(&teacher, &ids, k, temp).unwrap();
    let t_lps_f32: Vec<f32> = t_lps.clone();

    let ids_u32: Vec<u32> = ids.iter().map(|&x| x as u32).collect();
    let inp = coeus_tensor::Tensor::from_slice([1, ids_u32.len()], &ids_u32).unwrap();
    let hidden = model.forward_hidden_u32(&inp, 0, None).unwrap();
    let anchor_hidden = teacher.forward_hidden_u32(&inp, 0, None).unwrap().tensor;

    let loss_cfg = HybridDistillationConfig {
        ce_weight: 0.4,
        kd_weight: 0.6,
        anchor_kl_weight: 0.15,
        temperature: temp,
        divergence: DivergenceKind::ForwardKl,
        chunk_tokens: 2,
        ..HybridDistillationConfig::default()
    };
    let loss_scale = 0.5_f64;

    let (chunked_loss, chunked_hgrad) = coeus_llm::distill::chunked_lm_head_distill_loss_and_grad(
        &model,
        &hidden,
        &targets,
        &mask,
        Some((&t_ids, &t_lps_f32, k)),
        Some(&anchor_hidden),
        &loss_cfg,
        loss_scale,
    )
    .unwrap();
    let chunked_emb_grad = model
        .embed_tokens
        .weight
        .grad()
        .unwrap()
        .as_slice()
        .to_vec();

    // Unchunked reference on fresh model clone.
    let model_ref = CausalLm::<f32, MoiraiBackend>::new(model.config.clone(), 88).unwrap();
    let hidden_ref = model_ref.forward_hidden_u32(&inp, 0, None).unwrap();
    let h_ref_var = coeus_autograd::Var::new(hidden_ref.tensor.clone(), true).unwrap();
    let logits_ref = model_ref.project_lm_head(&h_ref_var).unwrap();
    let logits_2d =
        coeus_autograd::reshape(&logits_ref, [ids.len(), model_ref.config.vocab_size]).unwrap();
    let anchor_logits_ref = model_ref
        .project_lm_head(&coeus_autograd::Var::new(anchor_hidden, false).unwrap())
        .unwrap()
        .tensor
        .reshape([ids.len(), model_ref.config.vocab_size]);
    let ref_loss = coeus_llm::distill::hybrid_distill_loss(
        &logits_2d,
        &targets,
        &mask,
        coeus_llm::distill::TeacherSupervision::SparseTopK {
            ids: &t_ids,
            logprobs: &t_lps_f32,
            k,
        },
        Some(&anchor_logits_ref),
        &loss_cfg,
    )
    .unwrap();
    let ref_loss_val = f64::from(ref_loss.tensor.as_slice()[0]);
    let seed = coeus_tensor::Tensor::full([1], loss_scale as f32).unwrap();
    ref_loss.backward_with_seed(seed).unwrap();
    let ref_hgrad = h_ref_var.grad().unwrap().as_slice().to_vec();
    let ref_emb_grad = model_ref
        .embed_tokens
        .weight
        .grad()
        .unwrap()
        .as_slice()
        .to_vec();

    assert!(
        (chunked_loss - ref_loss_val).abs() < 1e-4,
        "loss mismatch: chunked={chunked_loss} ref={ref_loss_val}"
    );
    let max_h_diff = chunked_hgrad
        .as_slice()
        .iter()
        .zip(ref_hgrad.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(max_h_diff < 1e-4, "hidden grad max diff={max_h_diff}");
    let max_e_diff = chunked_emb_grad
        .iter()
        .zip(ref_emb_grad.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_e_diff < 1e-4,
        "lm_head/embed grad max diff={max_e_diff}"
    );
}

#[test]
fn forward_hidden_with_taps_u32_matches_with_and_without_checkpointing() {
    let tok = ByteTokenizer;
    let mut cfg = CausalLmConfig::tiny_scratch(tok.vocab_size());
    cfg.num_hidden_layers = 2;
    cfg.max_position_embeddings = 16;
    cfg.gradient_checkpointing = false;
    let m_plain = CausalLm::<f32, MoiraiBackend>::new(cfg.clone(), 91).unwrap();
    cfg.gradient_checkpointing = true;
    let m_ckpt = CausalLm::<f32, MoiraiBackend>::new(cfg, 91).unwrap();

    let inp = coeus_tensor::Tensor::from_slice([1, 6], &[1u32, 3, 5, 7, 9, 11]).unwrap();
    let (h_p, taps_p) = m_plain
        .forward_hidden_with_taps_u32(&inp, 0, &[0, 1])
        .unwrap();
    let (h_c, taps_c) = m_ckpt
        .forward_hidden_with_taps_u32(&inp, 0, &[0, 1])
        .unwrap();
    assert_eq!(taps_p.len(), 2);
    assert_eq!(taps_c.len(), 2);
    for (&a, &b) in h_p
        .tensor
        .as_slice()
        .iter()
        .zip(h_c.tensor.as_slice().iter())
    {
        assert!((a - b).abs() < 1e-5);
    }
    for (tp, tc) in taps_p.iter().zip(taps_c.iter()) {
        for (&a, &b) in tp.tensor.as_slice().iter().zip(tc.tensor.as_slice().iter()) {
            assert!((a - b).abs() < 1e-5);
        }
    }
    assert!(m_plain.forward_hidden_with_taps_u32(&inp, 0, &[2]).is_err());
}

#[test]
fn fast_sampling_is_deterministic_and_handles_filters() {
    let tok = ByteTokenizer;
    let mut cfg = CausalLmConfig::tiny_scratch(tok.vocab_size());
    cfg.max_position_embeddings = 32;
    let model = CausalLm::<f32, MoiraiBackend>::new(cfg, 99).unwrap();
    let prompt = vec![1usize, 4, 8, 12];
    let gcfg = GenerationConfig {
        max_new_tokens: 12,
        temperature: 0.8,
        top_k: 10,
        top_p: 0.9,
        min_p: 0.05,
        repetition_penalty: 1.15,
        seed: 777,
        stop_token_ids: Vec::new(),
    };
    let a = generate(&model, &prompt, &gcfg).unwrap();
    let b = generate(&model, &prompt, &gcfg).unwrap();
    assert_eq!(a, b);
    assert_eq!(a.len(), 12);

    // Greedy mode determinism.
    let g0 = GenerationConfig {
        temperature: 0.0,
        ..gcfg
    };
    let c = generate(&model, &prompt, &g0).unwrap();
    let d = generate(&model, &prompt, &g0).unwrap();
    assert_eq!(c, d);
}

#[test]
fn lskd_standardization_parity_serde_and_mismatch_rejection() {
    use coeus_llm::distill::{
        extract_teacher_topk_logits_chunked_with_lskd, standardize_logits_rows,
    };
    // Shift and scale invariance check on standardize_logits_rows.
    let raw = coeus_autograd::Var::<f32, MoiraiBackend>::new(
        coeus_tensor::Tensor::<f32, MoiraiBackend>::from_slice(
            [2, 4],
            &[1.0_f32, 3.0, -2.0, 5.0, 0.2, 0.4, -0.1, 0.9],
        )
        .unwrap(),
        false,
    )
    .unwrap();
    let scaled = coeus_autograd::Var::<f32, MoiraiBackend>::new(
        coeus_tensor::Tensor::<f32, MoiraiBackend>::from_slice(
            [2, 4],
            &raw.tensor
                .as_slice()
                .iter()
                .map(|&v| v * 5.0 + 100.0)
                .collect::<Vec<_>>(),
        )
        .unwrap(),
        false,
    )
    .unwrap();
    let z1 = standardize_logits_rows(&raw, 1e-6).unwrap();
    let z2 = standardize_logits_rows(&scaled, 1e-6).unwrap();
    for (&a, &b) in z1.tensor.as_slice().iter().zip(z2.tensor.as_slice().iter()) {
        assert!((a - b).abs() < 1e-3, "LSKD invariance: {a} vs {b}");
    }

    // Legacy v1 JSONL without logit_standardized defaults to false.
    let v1_json = r#"{"example_id":"legacy","input_ids":[1,2],"target_ids":[2,3],"assistant_mask":[false,true],"temperature":2.0,"top_k":1,"top_k_ids":[2,3],"top_k_logprobs":[0.0,0.0]}"#;
    let parsed_v1: TeacherExampleRecord = serde_json::from_str(v1_json).unwrap();
    assert!(!parsed_v1.logit_standardized);

    let tok = ByteTokenizer;
    let mut cfg = CausalLmConfig::tiny_scratch(tok.vocab_size());
    cfg.max_position_embeddings = 16;
    let teacher = CausalLm::<f32, MoiraiBackend>::new(cfg.clone(), 120).unwrap();
    let mut student = CausalLm::<f32, MoiraiBackend>::new(cfg, 121).unwrap();
    student.inject_lora(&LoraConfig::default(), 122).unwrap();

    let ids = vec![1usize, 3, 5, 7, 9];
    let targets = vec![3usize, 5, 7, 9, 11];
    let mask = vec![false, false, true, true, true];
    let (t_ids, t_lps) =
        extract_teacher_topk_logits_chunked_with_lskd(&teacher, &ids, 8, 2.0, 4, true, 1e-6)
            .unwrap();

    // Parity between chunked LSKD loss/grad and unchunked hybrid_distill_loss.
    let ids_u32: Vec<u32> = ids.iter().map(|&x| x as u32).collect();
    let inp = coeus_tensor::Tensor::from_slice([1, ids_u32.len()], &ids_u32).unwrap();
    let h_stu = student.forward_hidden_u32(&inp, 0, None).unwrap();
    let lskd_cfg = HybridDistillationConfig {
        ce_weight: 0.3,
        kd_weight: 0.7,
        anchor_kl_weight: 0.0,
        temperature: 2.0,
        divergence: DivergenceKind::ForwardKl,
        chunk_tokens: 2,
        logit_standardize: true,
        logit_std_eps: 1e-6,
    };
    let (chunked_l, chunked_hg) = coeus_llm::distill::chunked_lm_head_distill_loss_and_grad(
        &student,
        &h_stu,
        &targets,
        &mask,
        Some((&t_ids, &t_lps, 8)),
        None,
        &lskd_cfg,
        1.0,
    )
    .unwrap();
    let h_ref = coeus_autograd::Var::new(h_stu.tensor.clone(), true).unwrap();
    let l_ref_2d = coeus_autograd::reshape(
        &student.project_lm_head(&h_ref).unwrap(),
        [ids.len(), student.config.vocab_size],
    )
    .unwrap();
    let ref_l = coeus_llm::distill::hybrid_distill_loss(
        &l_ref_2d,
        &targets,
        &mask,
        coeus_llm::distill::TeacherSupervision::SparseTopK {
            ids: &t_ids,
            logprobs: &t_lps,
            k: 8,
        },
        None,
        &lskd_cfg,
    )
    .unwrap();
    let ref_val = f64::from(ref_l.tensor.as_slice()[0]);
    ref_l.backward().unwrap();
    let ref_hg = h_ref.grad().unwrap().as_slice().to_vec();
    assert!((chunked_l - ref_val).abs() < 1e-4);
    for (&a, &b) in chunked_hg.as_slice().iter().zip(ref_hg.iter()) {
        assert!((a - b).abs() < 1e-4);
    }

    // Mismatch between teacher logit_standardized=true and cfg.logit_standardize=false must error.
    let bad_sample = TrainingSample {
        input_ids: ids,
        target_ids: targets,
        assistant_mask: mask,
        teacher_top_ids: Some(t_ids),
        teacher_top_logprobs: Some(t_lps),
        top_k: 8,
        teacher_temperature: Some(2.0),
        teacher_logit_standardized: Some(true),
    };
    let mut trainer = DistillationTrainer::new(
        &student,
        TrainerConfig {
            loss: HybridDistillationConfig {
                logit_standardize: false,
                ..lskd_cfg
            },
            ..TrainerConfig::default()
        },
    )
    .unwrap();
    assert!(trainer
        .train_step(&mut student, std::slice::from_ref(&bad_sample))
        .is_err());
}

#[test]
fn temperature_and_jsd_beta_schedules_and_mismatch_guard() {
    use coeus_llm::distill::{DivergenceSchedule, TemperatureSchedule};
    let t_lin = TemperatureSchedule::Linear {
        start: 4.0,
        end: 1.0,
    };
    assert!(t_lin.validate().is_ok());
    assert!((t_lin.at(1, 5) - 4.0).abs() < 1e-12);
    assert!((t_lin.at(3, 5) - 2.5).abs() < 1e-12);
    assert!((t_lin.at(5, 5) - 1.0).abs() < 1e-12);

    let t_cos = TemperatureSchedule::Cosine {
        start: 4.0,
        end: 1.0,
    };
    assert!((t_cos.at(1, 5) - 4.0).abs() < 1e-12);
    assert!((t_cos.at(3, 5) - 2.5).abs() < 1e-12);
    assert!((t_cos.at(5, 5) - 1.0).abs() < 1e-12);
    assert!(TemperatureSchedule::Constant(0.0).validate().is_err());

    let d_jsd = DivergenceSchedule::JsdBetaCosine {
        start_beta: 0.9,
        end_beta: 0.1,
    };
    assert!(d_jsd.validate().is_ok());
    match d_jsd.at(1, 5) {
        DivergenceKind::GeneralizedJsd { beta } => assert!((beta - 0.9).abs() < 1e-12),
        other => panic!("expected GeneralizedJsd, got {other:?}"),
    }
    match d_jsd.at(5, 5) {
        DivergenceKind::GeneralizedJsd { beta } => assert!((beta - 0.1).abs() < 1e-12),
        other => panic!("expected GeneralizedJsd, got {other:?}"),
    }
    assert!(DivergenceSchedule::JsdBetaCosine {
        start_beta: 1.0,
        end_beta: 0.1,
    }
    .validate()
    .is_err());

    let tok = ByteTokenizer;
    let mut cfg = CausalLmConfig::tiny_scratch(tok.vocab_size());
    cfg.max_position_embeddings = 16;
    let mut student = CausalLm::<f32, MoiraiBackend>::new(cfg, 130).unwrap();
    student
        .inject_lora(
            &LoraConfig {
                rank: 4,
                alpha: 8.0,
                use_dora: true,
                ..LoraConfig::default()
            },
            131,
        )
        .unwrap();
    let mut trainer = DistillationTrainer::new(
        &student,
        TrainerConfig {
            learning_rate: 1e-3,
            total_steps: 4,
            warmup_steps: 1,
            temperature_schedule: Some(TemperatureSchedule::Cosine {
                start: 3.0,
                end: 1.0,
            }),
            divergence_schedule: Some(d_jsd),
            loss: HybridDistillationConfig {
                ce_weight: 0.5,
                kd_weight: 0.5,
                anchor_kl_weight: 0.0,
                chunk_tokens: 8,
                ..HybridDistillationConfig::default()
            },
            ..TrainerConfig::default()
        },
    )
    .unwrap();
    let seq_sample = TrainingSample {
        input_ids: vec![1, 2, 3, 4],
        target_ids: vec![2, 3, 4, 5],
        assistant_mask: vec![false, true, true, true],
        teacher_top_ids: None,
        teacher_top_logprobs: None,
        top_k: 0,
        teacher_temperature: None,
        teacher_logit_standardized: None,
    };
    let m1 = trainer
        .train_step(&mut student, std::slice::from_ref(&seq_sample))
        .unwrap();
    let m2 = trainer
        .train_step(&mut student, std::slice::from_ref(&seq_sample))
        .unwrap();
    assert!((m1.temperature - 3.0).abs() < 1e-12);
    assert!(m2.temperature < m1.temperature);

    // Reject annealing against a fixed-temperature cached teacher record.
    let mismatch_sample = TrainingSample {
        teacher_top_ids: Some(vec![1; 4]),
        teacher_top_logprobs: Some(vec![0.0; 4]),
        top_k: 1,
        teacher_temperature: Some(2.0),
        teacher_logit_standardized: Some(false),
        ..seq_sample
    };
    assert!(trainer
        .train_step(&mut student, std::slice::from_ref(&mismatch_sample))
        .is_err());
}

#[test]
fn hidden_distill_alignment_projectors_and_convergence() {
    use coeus_llm::distill::{
        compute_hidden_distill_loss, HiddenDistillKind, HiddenDistillProjectors, LayerAlignment,
    };
    use coeus_optim::Optimizer;
    let uniform = LayerAlignment::Uniform { num_taps: 2 }
        .resolve(4, 8)
        .unwrap();
    assert_eq!(uniform, vec![(1, 3), (3, 7)]);
    assert!(LayerAlignment::Explicit(vec![(4, 0)])
        .resolve(4, 8)
        .is_err());

    let s_data: Vec<f32> = (0..(4 * 6)).map(|i| ((i as f32) * 0.19).sin()).collect();
    let t_data: Vec<f32> = (0..(4 * 8)).map(|i| ((i as f32) * 0.23).cos()).collect();
    let mask = [false, true, true, true];
    let t_tap = coeus_tensor::Tensor::from_slice([1, 4, 8], &t_data).unwrap();

    for kind in [HiddenDistillKind::Cosine, HiddenDistillKind::NormalizedMse] {
        let mut projs = HiddenDistillProjectors::<f32, MoiraiBackend>::new(1, 6, 8, 55).unwrap();
        let mut opt =
            coeus_optim::AdamW::with_defaults(projs.named_parameters(), 0.08, 0.0).unwrap();
        let mut losses = Vec::new();
        for _ in 0..12 {
            opt.zero_grad().unwrap();
            let s_tap = coeus_autograd::Var::new(
                coeus_tensor::Tensor::from_slice([1, 4, 6], &s_data).unwrap(),
                true,
            )
            .unwrap();
            let loss = compute_hidden_distill_loss(
                std::slice::from_ref(&s_tap),
                std::slice::from_ref(&t_tap),
                &mask,
                &projs,
                kind,
                1e-6,
            )
            .unwrap();
            losses.push(loss.tensor.as_slice()[0]);
            loss.backward().unwrap();
            // Masked token 0 must have zero gradient.
            let g_s = s_tap.grad().unwrap();
            for d in 0..6 {
                assert!(g_s.as_slice()[d].abs() < 1e-7);
            }
            opt.step().unwrap();
            let vars: Vec<_> = opt.params.iter().map(|p| p.var.clone()).collect();
            projs.load_parameters(&vars);
        }
        assert!(
            losses.last().unwrap() < losses.first().unwrap(),
            "hidden distill {kind:?} failed to converge: {losses:?}"
        );
    }
}

#[test]
fn dora_safetensors_roundtrip_and_no_weight_decay() {
    let tok = ByteTokenizer;
    let mut cfg = CausalLmConfig::tiny_scratch(tok.vocab_size());
    cfg.max_position_embeddings = 16;
    let mut model = CausalLm::<f32, MoiraiBackend>::new(cfg.clone(), 140).unwrap();
    model
        .inject_lora(
            &LoraConfig {
                rank: 4,
                alpha: 8.0,
                dropout: 0.0,
                use_dora: true,
                ..LoraConfig::default()
            },
            141,
        )
        .unwrap();

    let mut trainer = DistillationTrainer::new(
        &model,
        TrainerConfig {
            learning_rate: 1e-2,
            weight_decay: 0.1,
            total_steps: 4,
            warmup_steps: 1,
            loss: HybridDistillationConfig {
                ce_weight: 1.0,
                kd_weight: 0.0,
                anchor_kl_weight: 0.05,
                chunk_tokens: 8,
                ..HybridDistillationConfig::default()
            },
            ..TrainerConfig::default()
        },
    )
    .unwrap();
    // Verify lora_magnitude is excluded from weight decay.
    let mut saw_mag = false;
    for (p, &wd) in trainer
        .optimizer
        .params
        .iter()
        .zip(trainer.optimizer.param_weight_decays.iter())
    {
        if p.name.contains("lora_magnitude") {
            saw_mag = true;
            assert!(
                wd.abs() < 1e-12,
                "expected zero weight_decay for {}, got {wd}",
                p.name
            );
        }
    }
    assert!(saw_mag);

    let sample = TrainingSample {
        input_ids: vec![1, 4, 7, 10],
        target_ids: vec![4, 7, 10, 13],
        assistant_mask: vec![false, true, true, true],
        teacher_top_ids: None,
        teacher_top_logprobs: None,
        top_k: 0,
        teacher_temperature: None,
        teacher_logit_standardized: None,
    };
    for _ in 0..3 {
        trainer
            .train_step(&mut model, std::slice::from_ref(&sample))
            .unwrap();
    }

    let tmp_path = std::env::temp_dir().join(format!(
        "coeus_dora_adapter_{}.safetensors",
        std::process::id()
    ));
    model.save_trainable_safetensors(&tmp_path).unwrap();

    let mut reloaded = CausalLm::<f32, MoiraiBackend>::new(cfg, 140).unwrap();
    reloaded.load_adapter_safetensors(&tmp_path).unwrap();
    let _ = std::fs::remove_file(&tmp_path);
    assert!(reloaded.lora_config.as_ref().unwrap().use_dora);

    let inp = coeus_tensor::Tensor::from_slice([1, 4], &[1u32, 4, 7, 10]).unwrap();
    let l1 = model.forward_logits_u32(&inp, 0, None).unwrap();
    let l2 = reloaded.forward_logits_u32(&inp, 0, None).unwrap();
    for (&a, &b) in l1.tensor.as_slice().iter().zip(l2.tensor.as_slice().iter()) {
        assert!((a - b).abs() < 1e-5, "DoRA roundtrip mismatch: {a} vs {b}");
    }
}

#[test]
fn load_adapter_safetensors_rejects_dora_rank_and_target_mismatches() {
    let tok = ByteTokenizer;
    let mut cfg = CausalLmConfig::tiny_scratch(tok.vocab_size());
    cfg.max_position_embeddings = 16;

    let mut dora_model = CausalLm::<f32, MoiraiBackend>::new(cfg.clone(), 201).unwrap();
    dora_model
        .inject_lora(
            &LoraConfig {
                rank: 4,
                alpha: 8.0,
                use_dora: true,
                ..LoraConfig::default()
            },
            202,
        )
        .unwrap();
    let dora_path = std::env::temp_dir().join(format!(
        "coeus_dora_mismatch_{}.safetensors",
        std::process::id()
    ));
    dora_model.save_trainable_safetensors(&dora_path).unwrap();

    // Loading DoRA checkpoint into active plain LoRA must fail.
    let mut plain_model = CausalLm::<f32, MoiraiBackend>::new(cfg.clone(), 201).unwrap();
    plain_model
        .inject_lora(
            &LoraConfig {
                rank: 4,
                alpha: 8.0,
                use_dora: false,
                ..LoraConfig::default()
            },
            203,
        )
        .unwrap();
    assert!(plain_model.load_adapter_safetensors(&dora_path).is_err());

    // Loading plain LoRA checkpoint into active DoRA must fail.
    let plain_path = std::env::temp_dir().join(format!(
        "coeus_plain_mismatch_{}.safetensors",
        std::process::id()
    ));
    plain_model.save_trainable_safetensors(&plain_path).unwrap();
    assert!(dora_model.load_adapter_safetensors(&plain_path).is_err());

    // Mismatched rank must fail.
    let mut rank8_dora = CausalLm::<f32, MoiraiBackend>::new(cfg.clone(), 201).unwrap();
    rank8_dora
        .inject_lora(
            &LoraConfig {
                rank: 8,
                alpha: 8.0,
                use_dora: true,
                ..LoraConfig::default()
            },
            204,
        )
        .unwrap();
    assert!(rank8_dora.load_adapter_safetensors(&dora_path).is_err());

    // Mismatched target_modules must fail.
    let mut qonly_dora = CausalLm::<f32, MoiraiBackend>::new(cfg, 201).unwrap();
    qonly_dora
        .inject_lora(
            &LoraConfig {
                rank: 4,
                alpha: 8.0,
                dropout: 0.0,
                target_modules: vec!["q_proj".to_owned()],
                use_dora: true,
            },
            205,
        )
        .unwrap();
    assert!(qonly_dora.load_adapter_safetensors(&dora_path).is_err());

    let _ = std::fs::remove_file(&dora_path);
    let _ = std::fs::remove_file(&plain_path);
}

#[test]
fn generate_rejects_invalid_min_p_top_p_and_cli_lskd_flag() {
    let tok = ByteTokenizer;
    let mut cfg = CausalLmConfig::tiny_scratch(tok.vocab_size());
    cfg.max_position_embeddings = 16;
    let model = CausalLm::<f32, MoiraiBackend>::new(cfg, 210).unwrap();
    let prompt = vec![1usize, 2, 3];

    for bad_min_p in [-0.1, 1.1, f64::NAN, f64::INFINITY] {
        let res = generate(
            &model,
            &prompt,
            &GenerationConfig {
                max_new_tokens: 2,
                temperature: 0.7,
                min_p: bad_min_p,
                ..GenerationConfig::default()
            },
        );
        assert!(res.is_err(), "expected Err for min_p={bad_min_p}");
    }
    for bad_top_p in [-0.1, 1.1, f64::NAN, f64::INFINITY] {
        let res = generate(
            &model,
            &prompt,
            &GenerationConfig {
                max_new_tokens: 2,
                temperature: 0.7,
                top_p: bad_top_p,
                ..GenerationConfig::default()
            },
        );
        assert!(res.is_err(), "expected Err for top_p={bad_top_p}");
    }

    // CLI `generate` must reject unknown `--lskd` flag.
    let bin = env!("CARGO_BIN_EXE_coeus-llm");
    let output = std::process::Command::new(bin)
        .args(["generate", "--scratch", "--prompt", "hi", "--lskd"])
        .output()
        .unwrap();
    assert!(
        !output.status.success(),
        "expected `coeus-llm generate --lskd` to fail"
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("--lskd"),
        "expected stderr to mention --lskd, got: {stderr}"
    );
}

#[test]
fn zero_copy_single_token_decode_matches_forward_hidden_u32() {
    use coeus_tensor::Tensor;
    let tok = ByteTokenizer;
    let mut cfg = CausalLmConfig::tiny_scratch(tok.vocab_size());
    cfg.max_position_embeddings = 32;
    let model = CausalLm::<f32, MoiraiBackend>::new(cfg.clone(), 404).unwrap();
    let backend = MoiraiBackend::new();

    // Calling outside no_grad_guard() must fail cleanly.
    assert!(model.forward_hidden_single_token(1, 0, None).is_err());

    let _guard = coeus_autograd::no_grad_guard();
    // Out-of-range token id must fail cleanly.
    assert!(model
        .forward_hidden_single_token(cfg.vocab_size, 0, None)
        .is_err());

    // Exact parity at position 0 for token 0, mid-vocab, and last token.
    for token_id in [0usize, 7, cfg.vocab_size - 1] {
        let tok_t = Tensor::from_slice_on([1, 1], &[token_id as u32], &backend).unwrap();
        let ref_h = model.forward_hidden_u32(&tok_t, 0, None).unwrap();
        let got_h = model
            .forward_hidden_single_token(token_id, 0, None)
            .unwrap();
        assert_eq!(got_h.tensor.shape(), ref_h.tensor.shape());
        for (&a, &b) in got_h
            .tensor
            .as_slice()
            .iter()
            .zip(ref_h.tensor.as_slice().iter())
        {
            assert!((a - b).abs() < 1e-6, "tok={token_id} hidden: {a} vs {b}");
        }
    }

    // Exact parity with populated KV caches across multiple decode positions.
    let prompt_ids = [1u32, 5, 9, 13];
    let prompt_t = Tensor::from_slice_on([1, prompt_ids.len()], &prompt_ids, &backend).unwrap();
    let mut ref_caches = model.new_kv_caches();
    let mut got_caches = model.new_kv_caches();
    let _ = model
        .forward_hidden_u32(&prompt_t, 0, Some(&mut ref_caches))
        .unwrap();
    let _ = model
        .forward_hidden_u32(&prompt_t, 0, Some(&mut got_caches))
        .unwrap();
    for (offset, &tok_id) in [2usize, 42, cfg.vocab_size - 1].iter().enumerate() {
        let pos = prompt_ids.len() + offset;
        let step_t = Tensor::from_slice_on([1, 1], &[tok_id as u32], &backend).unwrap();
        let ref_l = model
            .forward_logits_u32(&step_t, pos, Some(&mut ref_caches))
            .unwrap();
        let got_l = model
            .forward_logits_single_token(tok_id, pos, Some(&mut got_caches))
            .unwrap();
        for (&a, &b) in got_l
            .tensor
            .as_slice()
            .iter()
            .zip(ref_l.tensor.as_slice().iter())
        {
            assert!((a - b).abs() < 1e-5, "pos={pos} logits: {a} vs {b}");
        }
    }
}

#[test]
fn auto_merged_dora_generation_matches_unmerged_dora_and_cli_flags() {
    use coeus_llm::generate_with_metrics;
    use coeus_tensor::Tensor;

    let tok = ByteTokenizer;
    let mut cfg = CausalLmConfig::tiny_scratch(tok.vocab_size());
    cfg.max_position_embeddings = 32;

    let mut dora_src = CausalLm::<f32, MoiraiBackend>::new(cfg.clone(), 505).unwrap();
    dora_src
        .inject_lora(
            &LoraConfig {
                rank: 4,
                alpha: 8.0,
                use_dora: true,
                ..LoraConfig::default()
            },
            506,
        )
        .unwrap();
    // Perturb lora_b and lora_magnitude so DoRA delta is strongly non-trivial.
    for (idx, p) in dora_src.trainable_vars_mut().into_iter().enumerate() {
        let n = p.tensor.numel();
        let shape = p.tensor.shape_cloned();
        if idx % 3 == 1 {
            let vals: Vec<f32> = (0..n)
                .map(|j| ((j + idx) as f32 * 0.13).sin() * 0.2)
                .collect();
            p.tensor = Tensor::from_slice(shape, &vals).unwrap();
        } else if idx % 3 == 2 {
            let vals: Vec<f32> = p.tensor.as_slice().iter().map(|&v| v * 1.15).collect();
            p.tensor = Tensor::from_slice(shape, &vals).unwrap();
        }
    }
    let ad_path = std::env::temp_dir().join(format!(
        "coeus_dora_automerge_{}.safetensors",
        std::process::id()
    ));
    dora_src.save_trainable_safetensors(&ad_path).unwrap();

    let mut unmerged = CausalLm::<f32, MoiraiBackend>::new(cfg.clone(), 505).unwrap();
    unmerged
        .load_adapter_safetensors_with_grad(&ad_path, false)
        .unwrap();
    for p in unmerged.trainable_named_parameters() {
        assert!(
            p.var.grad.is_none(),
            "inference adapter load must not allocate GradBuffer for '{}'",
            p.name
        );
    }

    let mut merged = CausalLm::<f32, MoiraiBackend>::new(cfg, 505).unwrap();
    merged
        .load_adapter_safetensors_with_grad(&ad_path, false)
        .unwrap();
    merged.merge_adapters().unwrap();
    assert!(!merged.lora_active);

    let prompt = vec![
        ByteTokenizer::BOS,
        b'H' as usize,
        b'i' as usize,
        b'!' as usize,
    ];
    let gen_cfg = GenerationConfig {
        max_new_tokens: 10,
        temperature: 0.0,
        repetition_penalty: 1.0,
        ..GenerationConfig::default()
    };
    let out_u = generate_with_metrics(&unmerged, &prompt, &gen_cfg).unwrap();
    let out_m = generate_with_metrics(&merged, &prompt, &gen_cfg).unwrap();
    assert_eq!(out_u.tokens, out_m.tokens);
    assert!(out_m.prefill_ms >= 0.0 && out_m.decode_ms >= 0.0 && out_m.tok_per_sec >= 0.0);
    assert!(out_m.decode_tokens >= out_m.tokens.len().saturating_sub(1));

    // Verify CLI help mentions --no-merge-adapter and output includes timing metrics.
    let bin = env!("CARGO_BIN_EXE_coeus-llm");
    let help = std::process::Command::new(bin)
        .args(["generate", "--help"])
        .output()
        .unwrap();
    assert!(help.status.success());
    let help_out = String::from_utf8_lossy(&help.stdout);
    assert!(help_out.contains("--no-merge-adapter"));

    let gen_cmd = std::process::Command::new(bin)
        .args([
            "generate",
            "--scratch",
            "--prompt",
            "hi",
            "--max-new-tokens",
            "4",
            "--no-merge-adapter",
        ])
        .output()
        .unwrap();
    assert!(gen_cmd.status.success());
    let gen_stdout = String::from_utf8_lossy(&gen_cmd.stdout);
    for needle in [
        "prefill_ms=",
        "decode_tokens=",
        "decode_ms=",
        "tok_per_sec=",
    ] {
        assert!(
            gen_stdout.contains(needle),
            "expected '{needle}' in CLI stdout: {gen_stdout}"
        );
    }
    let _ = std::fs::remove_file(&ad_path);
}

#[test]
fn qwen3_and_llama3_pretokenization_matches_official_regex_rules() {
    // 1. Qwen3 mode: single-digit \p{N}, leading punct on letters, trailing newlines on punct.
    let qwen_json = serde_json::json!({
        "added_tokens": [
            {"id": 100, "content": "<|im_start|>", "special": true},
            {"id": 101, "content": "<|im_end|>", "special": true},
            {"id": 102, "content": "<think>", "special": false},
            {"id": 103, "content": "</think>", "special": false}
        ],
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {
                    "type": "Split",
                    "pattern": {
                        "Regex": "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"
                    }
                },
                { "type": "ByteLevel" }
            ]
        },
        "model": {
            "vocab": {
                "Ġ": 0, "Ċ": 1, "6": 2, "4": 3, "64": 4, "Ġ6": 5, "Ġ64": 6,
                "0": 7, ".": 8, "5": 9, "05": 10,
                "K": 11, "V": 12, "KV": 13, "_": 14, "B": 15, "_B": 16,
                "-": 17, "--": 18, "Ġ--": 19, "l": 20, "s": 21, "ls": 22, "-l": 23, "-ls": 24,
                ":": 25, ":Ċ": 26
            },
            "merges": [
                "6 4", "Ġ 6", "Ġ6 4", "0 5", "K V", "_ B", "- -", "Ġ --",
                "- l", "-l s", "l s", ": Ċ"
            ]
        }
    });
    let qwen = BpeTokenizer::from_hf_json_str(&qwen_json.to_string()).unwrap();
    assert_eq!(qwen.pre_tokenizer_mode(), coeus_llm::PreTokenizerMode::Qwen);
    assert_eq!(qwen.suggested_chat_template(), Some(ChatTemplate::ChatMl));

    // In Qwen3, " 64" MUST split as [" ", "6", "4"] — NEVER merge "Ġ64" or "64"!
    assert_eq!(qwen.encode(" 64"), vec![0, 2, 3]);
    // "0.05" MUST split digits individually: ["0", ".", "0", "5"] -> never merge "05".
    assert_eq!(qwen.encode("0.05"), vec![7, 8, 7, 9]);
    // "KV_B" splits as ["KV", "_B"] (leading '_' attached to letters!), NOT ["KV", "_", "B"].
    assert_eq!(qwen.encode("KV_B"), vec![13, 16]);
    // " --ls" splits as [" --", "ls"], while "-ls" attaches leading '-' -> ["-ls"].
    assert_eq!(qwen.encode(" --ls"), vec![19, 22]);
    assert_eq!(qwen.encode("-ls"), vec![24]);
    // ":\n" keeps trailing newline attached to punctuation -> [":Ċ"].
    assert_eq!(qwen.encode(":\n"), vec![26]);
    // Atomic non-special <think>/</think> tokens.
    assert_eq!(qwen.encode("<think>64</think>"), vec![102, 2, 3, 103]);

    // 2. Llama-3 mode: \p{N}{1,3} allows 2-digit "64" to merge, while keeping space separate from digits.
    let llama_json = serde_json::json!({
        "added_tokens": [
            {"id": 100, "content": "<|begin_of_text|>", "special": true},
            {"id": 101, "content": "<|start_header_id|>", "special": true},
            {"id": 102, "content": "<|eot_id|>", "special": true}
        ],
        "pre_tokenizer": {
            "type": "Split",
            "pattern": {
                "Regex": "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"
            }
        },
        "model": {
            "vocab": { "Ġ": 0, "Ċ": 1, "6": 2, "4": 3, "64": 4, "Ġ64": 6 },
            "merges": ["6 4", "Ġ 64"]
        }
    });
    let llama = BpeTokenizer::from_hf_json_str(&llama_json.to_string()).unwrap();
    assert_eq!(
        llama.pre_tokenizer_mode(),
        coeus_llm::PreTokenizerMode::Llama3
    );
    assert_eq!(llama.suggested_chat_template(), Some(ChatTemplate::Llama3));
    // Llama-3 splits " 64" as [" ", "64"] (space NOT attached to digits, 64 merged).
    assert_eq!(llama.encode(" 64"), vec![0, 4]);

    // 3. If a real Qwen3 tokenizer.json exists in the local HF cache, cross-check
    //    exact Qwen3 single-digit splitting and lossless round-trip on domain prompts.
    let home = std::env::var("HOME").unwrap_or_default();
    let real_qwen3 = std::path::PathBuf::from(home).join(
        ".cache/huggingface/hub/models--unsloth--Qwen3.6-27B-MLX-8bit/snapshots/78067073d2bf9795e5aabcfcd647bd36cf43c0b5/tokenizer.json",
    );
    if real_qwen3.exists() {
        let real_tok = BpeTokenizer::from_hf_json(&real_qwen3).unwrap();
        assert_eq!(
            real_tok.pre_tokenizer_mode(),
            coeus_llm::PreTokenizerMode::Qwen
        );
        assert_eq!(
            real_tok.suggested_chat_template(),
            Some(ChatTemplate::ChatMl)
        );
        // Official Qwen3 splits digits individually: " 64" -> [" ", "6", "4"] (3 tokens)
        assert_eq!(real_tok.encode(" 64").len(), 3);
        assert_eq!(real_tok.encode("151936").len(), 6);
        assert_eq!(real_tok.encode("0.05").len(), 4);
        for sample in [
            "coeus-llm distill --dora --lskd --jsd-anneal --lr 2e-4 --rank 8",
            "KV_BLOCK_SIZE = 64; AdamW::step_external(&mut params);",
            "Specific acoustic impedance Z = rho * c_0 = 1.48e6 Pa*s/m (Rayl).",
            "<think>\nCheck (1/c_0^2) d^2p/dt^2 = nabla^2 p.\n</think>\nDone:\n\nOK!",
        ] {
            let ids = real_tok.encode(sample);
            assert_eq!(
                real_tok.decode(&ids),
                sample,
                "round-trip failed for: {sample}"
            );
        }
    }
}

#[test]
fn answer_eval_suite_scores_domain_probes_think_tags_and_rustc() {
    use coeus_llm::continual::{
        evaluate_answer_suite, score_answer_probe, strip_think_block, AnswerEvalSuite, AnswerProbe,
        DomainTag,
    };

    // 1. strip_think_block edge cases
    assert_eq!(
        strip_think_block("<think>step 1</think>\nFinal Z = rho * c"),
        (Some("step 1"), "Final Z = rho * c", true)
    );
    assert_eq!(
        strip_think_block("<think>cut off mid-thought"),
        (Some("cut off mid-thought"), "", false)
    );
    assert_eq!(
        strip_think_block("orphan close</think>"),
        (None, "orphan close</think>", false)
    );
    assert_eq!(
        strip_think_block("Direct answer"),
        (None, "Direct answer", true)
    );
    assert_eq!(
        strip_think_block("<think>outer <think>inner</think>\nFinal"),
        (Some("outer <think>inner"), "Final", false)
    );

    // 2. Domain probe scoring: passing + forbidden + unbalanced think
    let probe = AnswerProbe {
        id: "cli_flags".to_owned(),
        domain: DomainTag::Rust,
        prompt: "List flags".to_owned(),
        required_all: vec!["--dora".to_owned(), "--lskd".to_owned()],
        required_any: vec![vec!["--jsd-anneal".to_owned(), "jsd".to_owned()]],
        forbidden: vec!["--ldora".to_owned(), "--sldora".to_owned()],
        check_rust_compile: false,
        rust_test_harness: None,
        require_balanced_think: true,
        max_new_tokens: 64,
    };
    let (ok, ans, fails) = score_answer_probe(
        &probe,
        "<think>Recall Atlas flags.</think>\nUse `--dora --lskd --jsd-anneal`.",
    );
    assert!(ok, "expected pass, got {fails:?}");
    assert!(ans.contains("--dora"));

    let (ok_bad, _, fails_bad) =
        score_answer_probe(&probe, "Use `--ldora --dora --lskd --jsd-anneal`.");
    assert!(!ok_bad);
    assert!(fails_bad.iter().any(|f| f.contains("forbidden")));

    let (ok_unclosed, _, fails_unclosed) =
        score_answer_probe(&probe, "<think>--dora --lskd --jsd-anneal");
    assert!(!ok_unclosed);
    assert!(fails_unclosed.iter().any(|f| f.contains("unbalanced")));

    // 3. Real rustc compile check (valid vs invalid Rust snippet)
    let rust_probe = AnswerProbe {
        id: "rust_dot".to_owned(),
        domain: DomainTag::Rust,
        prompt: "Write dot".to_owned(),
        required_all: vec!["pub fn dot".to_owned()],
        required_any: Vec::new(),
        forbidden: Vec::new(),
        check_rust_compile: true,
        rust_test_harness: None,
        require_balanced_think: true,
        max_new_tokens: 64,
    };
    let good_rust = "```rust\npub fn dot(a: &[f32], b: &[f32]) -> f32 {\n    a.iter().zip(b).map(|(x, y)| x * y).sum()\n}\n```";
    let (r_ok, _, r_fails) = score_answer_probe(&rust_probe, good_rust);
    assert!(r_ok, "valid rust snippet must pass rustc: {r_fails:?}");

    let bad_rust =
        "```rust\npub fn dot(a: &[f32], b: &[f32]) -> f32 { let x: usize = \"oops\"; x }\n```";
    let (r_bad, _, r_bad_fails) = score_answer_probe(&rust_probe, bad_rust);
    assert!(!r_bad, "invalid rust snippet must fail rustc");
    assert!(r_bad_fails.iter().any(|f| f.contains("failed rustc")));

    // 4. End-to-end suite execution on a tiny scratch model
    let tok = ByteTokenizer;
    let mut cfg = CausalLmConfig::tiny_scratch(tok.vocab_size());
    cfg.max_position_embeddings = 128;
    let model = CausalLm::<f32, MoiraiBackend>::new(cfg, 19).unwrap();
    let default_suite = AnswerEvalSuite::atlas_default();
    assert_eq!(default_suite.probes.len(), 6);

    // 3b. Strict atlas_default() probes must PASS textbook-exact answers AND REJECT
    //     wrong physics/math/stub-Rust answers (including Q4 PTQ drifts).
    let find_probe = |id: &str| {
        default_suite
            .probes
            .iter()
            .find(|p| p.id == id)
            .unwrap_or_else(|| panic!("missing probe {id}"))
    };
    let z_probe = find_probe("ultrasound_acoustic_impedance");
    assert!(
        score_answer_probe(
            z_probe,
            "Specific acoustic impedance is Z = rho * c with SI unit kg/(m²·s) (1 Rayl = 1 kg/(m²·s))."
        )
        .0
    );
    assert!(
        !score_answer_probe(z_probe, "Z = rho * c with SI unit 1000 kg/m²/s (Rayl).").0,
        "wrong 1000 kg/m²/s conversion must be rejected"
    );

    let mi_probe = find_probe("ultrasound_mechanical_index");
    assert!(
        score_answer_probe(
            mi_probe,
            "MI = p_r / sqrt(f_c), estimating non-thermal inertial acoustic cavitation."
        )
        .0
    );
    assert!(
        !score_answer_probe(
            mi_probe,
            "Mechanical Index MI = p_r / sqrt(f_c), estimating inertial acoustic shock at frequency f_c."
        )
        .0,
        "omitting cavitation must be rejected"
    );
    assert!(
        !score_answer_probe(
            mi_probe,
            "MI = p_r / sqrt(p_m) where p_m is mean arterial pressure in mmHg, estimating cavitation."
        )
        .0,
        "hallucinated denominator sqrt(p_m) without frequency/MHz must be rejected"
    );

    let wave_probe = find_probe("physics_wave_equation");
    assert!(score_answer_probe(wave_probe, "∇²p(r, t) - (1 / c_0²) ∂²p(r, t)/∂t² = 0").0);
    assert!(
        !score_answer_probe(wave_probe, "∇²p(r, t) - (c_0² / g) ∂²p(r, t)/∂t² = 0").0,
        "wrong c_0^2 / g coefficient must be rejected"
    );

    let dot_probe = find_probe("rust_compile_checked_dot_product");
    assert!(
        score_answer_probe(dot_probe, good_rust).0,
        "valid iterator dot product must pass compile + behavioral harness"
    );
    let stub_dot = "```rust\npub fn dot(_a: &[f32], _b: &[f32]) -> f32 { 0.0 }\n```";
    let (stub_ok, _, stub_fails) = score_answer_probe(dot_probe, stub_dot);
    assert!(
        !stub_ok && stub_fails.iter().any(|f| f.contains("behavioral harness")),
        "stub dot returning 0.0 must fail behavioral harness, got {stub_fails:?}"
    );

    let mini_suite = AnswerEvalSuite {
        probes: vec![AnswerProbe {
            id: "smoke".to_owned(),
            domain: DomainTag::Physics,
            prompt: "hi".to_owned(),
            required_all: Vec::new(),
            required_any: Vec::new(),
            forbidden: Vec::new(),
            check_rust_compile: false,
            rust_test_harness: None,
            require_balanced_think: false,
            max_new_tokens: 6,
        }],
    };
    let report = evaluate_answer_suite(
        &model,
        &tok,
        ChatTemplate::Plain,
        &mini_suite,
        Some(6),
        0.0,
        None,
    )
    .unwrap();
    assert_eq!(report.total_probes, 1);
    assert_eq!(report.outcomes[0].tokens_generated, 6);
}

#[test]
fn speculative_decoding_packed_weights_and_merge_export_contracts() {
    use coeus_llm::{
        generate_speculative_with_metrics, generate_with_metrics, GenerationConfig,
        SpeculativeConfig,
    };

    let tok = ByteTokenizer;
    let mut cfg = CausalLmConfig::tiny_scratch(tok.vocab_size());
    cfg.max_position_embeddings = 128;
    cfg.num_hidden_layers = 2;
    let mut model = CausalLm::<f32, MoiraiBackend>::new(cfg.clone(), 42).unwrap();
    let draft_same = model.clone();
    let draft_diff = CausalLm::<f32, MoiraiBackend>::new(cfg.clone(), 99).unwrap();

    // 1. Packed Gate+Up inference weights must match unpacked logits identically.
    let prompt_ids: Vec<usize> = tok.encode("fn dot(a: &[f32]) { fn dot(a: &[f32])");
    let gen_cfg = GenerationConfig {
        max_new_tokens: 20,
        temperature: 0.0,
        repetition_penalty: 1.0,
        ..GenerationConfig::default()
    };
    let baseline = generate_with_metrics(&model, &prompt_ids, &gen_cfg).unwrap();

    model.pack_inference_weights().unwrap();
    let packed = generate_with_metrics(&model, &prompt_ids, &gen_cfg).unwrap();
    assert_eq!(
        packed.tokens, baseline.tokens,
        "packed Gate+Up inference weights must produce identical greedy tokens"
    );

    // 2. Prompt-lookup speculative decoding must match baseline token-for-token.
    let spec_cfg = SpeculativeConfig {
        draft_tokens: 4,
        ngram_size: 3,
    };
    let spec_ngram =
        generate_speculative_with_metrics(&model, None, &prompt_ids, &gen_cfg, &spec_cfg).unwrap();
    assert_eq!(
        spec_ngram.generation.tokens, baseline.tokens,
        "prompt-lookup speculative decode must be token-for-token identical to greedy decode"
    );

    // 3. Self-draft (100% acceptance) must match baseline AND accept all proposed drafts!
    let spec_perfect = generate_speculative_with_metrics(
        &model,
        Some(&draft_same),
        &prompt_ids,
        &gen_cfg,
        &spec_cfg,
    )
    .unwrap();
    assert_eq!(spec_perfect.generation.tokens, baseline.tokens);
    assert!(spec_perfect.draft_proposed > 0);
    assert_eq!(
        spec_perfect.draft_accepted, spec_perfect.draft_proposed,
        "identical draft model must achieve 100% speculative acceptance"
    );
    assert!(
        spec_perfect.verify_steps < baseline.decode_tokens,
        "perfect speculative decode must execute fewer target forward steps ({} vs {})",
        spec_perfect.verify_steps,
        baseline.decode_tokens
    );

    // 4. Mismatched draft model (heavy KV rollback) must STILL match baseline token-for-token!
    let spec_mismatch = generate_speculative_with_metrics(
        &model,
        Some(&draft_diff),
        &prompt_ids,
        &gen_cfg,
        &spec_cfg,
    )
    .unwrap();
    assert_eq!(
        spec_mismatch.generation.tokens, baseline.tokens,
        "mismatched draft model with KV-cache rollback must remain 100% lossless"
    );

    // 5. SlidingWindow speculative decoding must stay 100% lossless across
    //    eviction boundaries (both window_size < 64 and window_size >= 64,
    //    both Absolute and CacheRelative RoPE) with mismatched draft model!
    for (win_sz, cache_rel) in [(8usize, false), (8usize, true), (64usize, false)] {
        let mut swa_cfg = cfg.clone();
        swa_cfg.max_position_embeddings = 192;
        swa_cfg.sliding_window = Some(win_sz);
        swa_cfg.num_sink_tokens = 4;
        swa_cfg.cache_relative_rope = cache_rel;
        let swa_target = CausalLm::<f32, MoiraiBackend>::new(swa_cfg.clone(), 42).unwrap();
        let swa_draft = CausalLm::<f32, MoiraiBackend>::new(swa_cfg, 99).unwrap();
        let long_prompt = if win_sz >= 64 {
            tok.encode(
                "fn dot(a: &[f32]) { let s = 0.0; } fn dot(a: &[f32]) { let s = 0.0; } fn dot(a: &[f32]) { let s = 0.0; }",
            )
        } else {
            tok.encode("fn dot(a: &[f32]) { fn dot")
        };
        let swa_gen_cfg = GenerationConfig {
            max_new_tokens: 16,
            temperature: 0.0,
            repetition_penalty: 1.0,
            ..GenerationConfig::default()
        };
        let swa_base = generate_with_metrics(&swa_target, &long_prompt, &swa_gen_cfg).unwrap();
        let swa_spec = generate_speculative_with_metrics(
            &swa_target,
            Some(&swa_draft),
            &long_prompt,
            &swa_gen_cfg,
            &spec_cfg,
        )
        .unwrap();
        assert_eq!(
            swa_spec.generation.tokens, swa_base.tokens,
            "SlidingWindow(win={win_sz}, cache_relative={cache_rel}) speculative decode diverged across eviction boundary"
        );
    }

    // Draft model validation rejects vocab mismatch and prompt > draft max_pos.
    let mut bad_vocab_cfg = cfg.clone();
    bad_vocab_cfg.vocab_size = cfg.vocab_size + 8;
    let bad_vocab_draft = CausalLm::<f32, MoiraiBackend>::new(bad_vocab_cfg, 11).unwrap();
    assert!(
        generate_speculative_with_metrics(
            &model,
            Some(&bad_vocab_draft),
            &prompt_ids,
            &gen_cfg,
            &spec_cfg
        )
        .is_err(),
        "vocab mismatch between target and draft must error"
    );
    let mut tiny_pos_cfg = cfg.clone();
    tiny_pos_cfg.max_position_embeddings = 4;
    let tiny_pos_draft = CausalLm::<f32, MoiraiBackend>::new(tiny_pos_cfg, 12).unwrap();
    assert!(
        generate_speculative_with_metrics(
            &model,
            Some(&tiny_pos_draft),
            &prompt_ids,
            &gen_cfg,
            &spec_cfg
        )
        .is_err(),
        "prompt exceeding draft max_position_embeddings must error"
    );

    // 6. Merge + save_merged_checkpoint_dir (f16) + same-dir non-truncation + cast_to_f16_on round-trip.
    let mut lora_model = CausalLm::<f32, MoiraiBackend>::new(cfg, 42).unwrap();
    lora_model
        .inject_lora(&coeus_nn::LoraConfig::default(), 7)
        .unwrap();
    lora_model.merge_adapters().unwrap();
    let f16_cpu = lora_model.cast_to_f16_on::<MoiraiBackend>().unwrap();
    assert_eq!(f16_cpu.config.hidden_size, lora_model.config.hidden_size);

    let out_dir =
        std::env::temp_dir().join(format!("coeus_llm_merged_ckpt_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&out_dir);
    std::fs::create_dir_all(&out_dir).unwrap();
    std::fs::write(out_dir.join("config.json"), r#"{"sentinel":true}"#).unwrap();
    lora_model
        .save_merged_checkpoint_dir(Some(&out_dir), &out_dir, true)
        .unwrap();
    assert!(out_dir.join("model.safetensors").exists());
    assert_eq!(
        std::fs::read_to_string(out_dir.join("config.json")).unwrap(),
        r#"{"sentinel":true}"#,
        "save_merged_checkpoint_dir must not truncate config.json when source_dir == output_dir"
    );
    let _ = std::fs::remove_dir_all(&out_dir);

    // 6. CLI smoke test for `eval-answers --scratch --max-new-tokens 4 --json`
    let bin = env!("CARGO_BIN_EXE_coeus-llm");
    let eval_cmd = std::process::Command::new(bin)
        .args([
            "eval-answers",
            "--scratch",
            "--max-new-tokens",
            "4",
            "--speculative-draft",
            "2",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(
        eval_cmd.status.success(),
        "eval-answers failed: {}",
        String::from_utf8_lossy(&eval_cmd.stderr)
    );
    let report: coeus_llm::continual::AnswerEvalReport =
        serde_json::from_slice(&eval_cmd.stdout).unwrap();
    assert_eq!(report.total_probes, 6);
}

#[test]
fn replay_buffer_small_batch_never_starves_lower_weight_domains_and_generation_config_eos_merges() {
    let domains = [
        DomainTag::Ultrasound,
        DomainTag::Physics,
        DomainTag::Biology,
        DomainTag::Rust,
        DomainTag::General,
    ];
    let mut replay = ReplayBuffer::new();
    for (di, &dom) in domains.iter().enumerate() {
        for k in 0..3 {
            replay.push(ConversationRecord {
                conversation_id: format!("dom-{di}-{k}"),
                source_model: "test".to_owned(),
                timestamp: None,
                domain_tags: vec![dom],
                turns: vec![
                    ChatTurn {
                        role: ChatRole::User,
                        content: "q".to_owned(),
                        reasoning: None,
                    },
                    ChatTurn {
                        role: ChatRole::Assistant,
                        content: "a".to_owned(),
                        reasoning: None,
                    },
                ],
                quality_score: 1.0,
                verification: VerificationStatus::Unverified,
            });
        }
    }
    let cfg = ReplayConfig {
        new_ratio: 0.0,
        seed: 7,
        ..ReplayConfig::default()
    };
    let mut hits: BTreeMap<DomainTag, usize> = BTreeMap::new();
    for _ in 0..30 {
        let batch = replay.next_batch(&[], 2, &cfg);
        assert_eq!(batch.len(), 2);
        for rec in batch {
            *hits.entry(rec.domain_tags[0]).or_insert(0) += 1;
        }
    }
    for dom in domains {
        assert!(
            hits.get(&dom).copied().unwrap_or(0) > 0,
            "domain {dom:?} starved under batch_size=2 across 30 draws: {hits:?}"
        );
    }

    // Sibling `generation_config.json` multi-EOS merge (e.g. Qwen3 `[151645, 151643]`).
    let dir = std::env::temp_dir().join(format!("coeus_llm_gen_eos_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
        dir.join("config.json"),
        r#"{
            "model_type": "qwen3",
            "vocab_size": 1000,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "eos_token_id": 995
        }"#,
    )
    .unwrap();
    std::fs::write(
        dir.join("generation_config.json"),
        r#"{"eos_token_id": [995, 993]}"#,
    )
    .unwrap();
    let parsed = CausalLmConfig::from_hf_json(&dir.join("config.json")).unwrap();
    assert_eq!(parsed.eos_token_id, Some(995));
    assert_eq!(parsed.eos_token_ids, vec![995, 993]);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn looped_from_causal_lm_init_strategies_compression_and_1m_rope() {
    use coeus_llm::{LoopInitStrategy, LoopedCausalLm, LoopedConfig, ModConfig, MolConfig};

    let mut base = CausalLmConfig::tiny_scratch(ByteTokenizer.vocab_size());
    base.num_hidden_layers = 8;
    base.max_position_embeddings = 1_048_576;
    base.rope_scaling = coeus_nn::RopeScaling::DualChunkYarn {
        factor: 256.0,
        original_max_position_embeddings: 4096,
        beta_fast: 32.0,
        beta_slow: 1.0,
        chunk_size: 4096,
        local_window: 512,
    };
    let teacher = CausalLm::<f32, MoiraiBackend>::new(base.clone(), 11).unwrap();

    for init in [
        LoopInitStrategy::StridedFirst,
        LoopInitStrategy::MiddleSlice,
        LoopInitStrategy::LayerAverage,
    ] {
        let cfg = LoopedConfig {
            base: base.clone(),
            prelude_layers: 1,
            core_blocks: 2,
            num_loops: 3,
            coda_layers: 1,
            shared_kv_across_loops: true,
            use_prelude_injection: true,
            log_length_scale_alpha: 0.1,
            rope_table_cap: 1024,
            mol: MolConfig {
                enabled: true,
                target_avg_loops: 2.0,
                budget_loss_weight: 0.05,
                exit_threshold: 0.85,
                min_loops: 1,
                ..MolConfig::default()
            },
            mod_cfg: ModConfig::default(),
            moh: None,
            moe: None,
            moe_upcycle: coeus_nn::MoeUpcycleStrategy::ReZeroShared,
        };
        let looped =
            LoopedCausalLm::<f32, MoiraiBackend>::from_causal_lm(&teacher, cfg, init, 4, 23)
                .unwrap();
        let stats = looped.memory_stats(Some(teacher.total_parameters()));
        assert_eq!(stats.unique_blocks, 4);
        assert_eq!(stats.effective_layers, 8);
        assert!(
            stats.param_compression_ratio > 1.0,
            "expected weight compression > 1.0, got {}",
            stats.param_compression_ratio
        );
        assert_eq!(stats.unique_kv_caches, 4);
        assert_eq!(stats.teacher_kv_caches, 8);
        assert!((stats.kv_compression_ratio - 2.0).abs() < 1e-9);
        assert!(
            stats.rope_table_bytes <= 6 * 1024 * 1024,
            "1M RoPE table must fit <= 6 MiB, got {}",
            stats.rope_table_bytes
        );

        let logits = looped.forward_logits(&[1, 2, 3, 4], 1).unwrap();
        assert_eq!(logits.tensor.shape(), &[1, 4, ByteTokenizer.vocab_size()]);
        let vals = logits.tensor.to_vec().unwrap();
        assert!(vals.iter().all(|v| v.is_finite()));
    }
}

#[test]
fn looped_shared_kv_chunked_prefill_mol_early_exit_and_mod_causality() {
    use coeus_llm::{LoopInitStrategy, LoopedCausalLm, LoopedConfig, ModConfig, MolConfig};

    let mut base = CausalLmConfig::tiny_scratch(ByteTokenizer.vocab_size());
    base.num_hidden_layers = 4;
    base.max_position_embeddings = 256;
    let teacher = CausalLm::<f32, MoiraiBackend>::new(base.clone(), 17).unwrap();

    // 1. Chunked prefill parity vs unchunked prefill (Shared-KV, MoL/MoD disabled for exact match).
    let cfg_exact = LoopedConfig {
        base: base.clone(),
        prelude_layers: 1,
        core_blocks: 1,
        num_loops: 3,
        coda_layers: 1,
        shared_kv_across_loops: true,
        use_prelude_injection: false,
        log_length_scale_alpha: 0.0,
        rope_table_cap: 256,
        mol: MolConfig {
            enabled: false,
            target_avg_loops: 2.0,
            budget_loss_weight: 0.0,
            exit_threshold: 0.99,
            min_loops: 1,
            ..MolConfig::default()
        },
        mod_cfg: ModConfig {
            enabled: false,
            capacity_ratio: 1.0,
            min_seq_len: 4,
            aux_loss_weight: 0.0,
            ..ModConfig::default()
        },
        moh: None,
        moe: None,
        moe_upcycle: coeus_nn::MoeUpcycleStrategy::ReZeroShared,
    };
    let looped_exact = LoopedCausalLm::<f32, MoiraiBackend>::from_causal_lm(
        &teacher,
        cfg_exact,
        LoopInitStrategy::StridedFirst,
        0,
        5,
    )
    .unwrap();
    let seq = [3_usize, 7, 11, 15, 19, 23, 27, 31];
    let mut c_full = looped_exact.allocate_kv_caches();
    let mut c_chunk = looped_exact.allocate_kv_caches();
    let out_full = looped_exact
        .forward_with_hidden_taps_and_aux(&seq, 1, 0, Some(&mut c_full))
        .unwrap();
    let last_chunk_h = looped_exact.prefill_chunked(&seq, 3, &mut c_chunk).unwrap();
    assert_eq!(c_full[0].total_seen(), seq.len());
    assert_eq!(c_full[1].total_seen(), seq.len());
    assert_eq!(c_chunk[1].total_seen(), seq.len());
    let d = base.hidden_size;
    let full_last = out_full
        .hidden
        .tensor
        .slice(&[(0, 1), (seq.len() - 1, seq.len()), (0, d)])
        .to_vec()
        .unwrap();
    let chunk_last = last_chunk_h.tensor.to_vec().unwrap();
    let max_diff = full_last
        .iter()
        .zip(chunk_last.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(max_diff < 1e-4, "chunked prefill max_diff={max_diff}");

    // 2. MoL hard early-exit skips loops when halting gates fire above exit_threshold.
    let cfg_mol = LoopedConfig {
        mol: MolConfig {
            enabled: true,
            target_avg_loops: 1.5,
            budget_loss_weight: 0.05,
            exit_threshold: 0.5,
            min_loops: 1,
            ..MolConfig::default()
        },
        ..looped_exact.config.clone()
    };
    let mut looped_mol = LoopedCausalLm::<f32, MoiraiBackend>::from_causal_lm(
        &teacher,
        cfg_mol,
        LoopInitStrategy::StridedFirst,
        4,
        13,
    )
    .unwrap();
    // Force gate 0 bias high so sigmoid(gate_0) > 0.5 triggers loop-0 early exit.
    let high_bias = coeus_tensor::Tensor::full_on([1], 6.0_f32, &MoiraiBackend).unwrap();
    looped_mol.mol_halting_gates[0].bias = Some(coeus_autograd::Var::new(high_bias, true).unwrap());
    let gen_out = looped_mol
        .generate_with_metrics(
            &[1, 2, 3, 4],
            &GenerationConfig {
                max_new_tokens: 6,
                temperature: 0.0,
                top_k: 0,
                top_p: 1.0,
                min_p: 0.0,
                repetition_penalty: 1.0,
                seed: 7,
                stop_token_ids: Vec::new(),
            },
            4,
        )
        .unwrap();
    assert_eq!(gen_out.decode_tokens, 5);
    assert!(
        gen_out.avg_loops_per_token < 2.0,
        "expected early exit < 2.0 loops, got {} (hist={:?})",
        gen_out.avg_loops_per_token,
        gen_out.loop_exit_histogram
    );
    assert!(gen_out.loop_exit_histogram[0] > 0);

    // 3. MoD prefill routing exact causality + router gradient flow + skipped % telemetry.
    let cfg_mod = LoopedConfig {
        mod_cfg: ModConfig {
            enabled: true,
            capacity_ratio: 0.5,
            min_seq_len: 4,
            aux_loss_weight: 0.05,
            ..ModConfig::default()
        },
        ..looped_exact.config.clone()
    };
    let mut looped_mod = LoopedCausalLm::<f32, MoiraiBackend>::from_causal_lm(
        &teacher,
        cfg_mod,
        LoopInitStrategy::StridedFirst,
        4,
        29,
    )
    .unwrap();
    let seq_a = [2_usize, 5, 8, 11, 14, 17, 20, 23];
    let seq_b = [2_usize, 5, 8, 11, 14, 17, 20, 61]; // perturb ONLY final token t=7
    let mut ca = looped_mod.allocate_kv_caches();
    let oa = looped_mod
        .forward_with_hidden_taps_and_aux(&seq_a, 1, 0, Some(&mut ca))
        .unwrap();
    assert!(
        oa.mod_tokens_skipped_pct > 0.0,
        "expected MoD skipped % > 0, got {}",
        oa.mod_tokens_skipped_pct
    );
    oa.mod_aux_loss.backward().unwrap();
    let router_grad = looped_mod.mod_routers[0].weight.grad().unwrap();
    let rg_norm: f32 = router_grad
        .to_vec()
        .unwrap()
        .iter()
        .map(|v| v * v)
        .sum::<f32>()
        .sqrt();
    assert!(
        rg_norm > 0.0 && rg_norm.is_finite(),
        "router grad norm={rg_norm}"
    );

    // Conditioned on stable routing (global top-cap selection is non-causal when
    // the perturbed final token crosses the capacity threshold), perturbing t=7
    // must leave prefix tokens 0..7 invariant through attention and scatter/gather.
    for router in &mut looped_mod.mod_routers {
        let shape = router.weight.tensor.shape_cloned();
        router.weight = coeus_autograd::Var::new(
            coeus_tensor::Tensor::zeros_on(shape, &MoiraiBackend).unwrap(),
            false,
        )
        .unwrap();
    }
    let mut ca = looped_mod.allocate_kv_caches();
    let mut cb = looped_mod.allocate_kv_caches();
    let oa = looped_mod
        .forward_with_hidden_taps_and_aux(&seq_a, 1, 0, Some(&mut ca))
        .unwrap();
    let ob = looped_mod
        .forward_with_hidden_taps_and_aux(&seq_b, 1, 0, Some(&mut cb))
        .unwrap();
    let va = oa.hidden.tensor.to_vec().unwrap();
    let vb = ob.hidden.tensor.to_vec().unwrap();
    let mut max_prefix_diff = 0.0_f32;
    for t in 0..(seq_a.len() - 1) {
        for c in 0..d {
            max_prefix_diff = max_prefix_diff.max((va[t * d + c] - vb[t * d + c]).abs());
        }
    }
    assert!(
        max_prefix_diff < 1e-5,
        "MoD broke causality under fixed routing: prefix max_diff={max_prefix_diff}"
    );
}

#[test]
fn looped_stage1_distill_and_stage2_grpo_cpu() {
    use coeus_llm::continual::eval::AnswerEvalSuite;
    use coeus_llm::distill::{
        compute_group_advantages, schulman_kl_scalar, score_grpo_completion, GrpoConfig,
        GrpoPrompt, GrpoTrainer, GrpoVerifierKind,
    };
    use coeus_llm::{
        LoopInitStrategy, LoopedCausalLm, LoopedConfig, LoopedDistillSample, LoopedDistillTrainer,
        ModConfig, MolConfig,
    };

    // GRPO pure math checks.
    let (zero_adv, skipped) = compute_group_advantages(&[1.0, 1.0, 1.0]);
    assert!(skipped);
    assert_eq!(zero_adv, vec![0.0, 0.0, 0.0]);
    let (adv, skipped2) = compute_group_advantages(&[0.0, 1.0]);
    assert!(!skipped2);
    assert!(adv[1] > 0.0 && adv[0] < 0.0);
    assert!((adv[0] + adv[1]).abs() < 1e-6);
    assert!(schulman_kl_scalar(100.0, -100.0).is_finite());
    assert!(schulman_kl_scalar(0.0, 0.0).abs() < 1e-12);

    // Loop efficiency bonus ONLY applies when passed == true.
    let suite = AnswerEvalSuite::atlas_default();
    let (p_fail, r_fail) = score_grpo_completion(
        &GrpoVerifierKind::ExactSubstring("impedance".to_owned()),
        &suite,
        "wrong answer",
        1.0,
        4,
        0.25,
    );
    assert!(!p_fail && r_fail == 0.0);
    let (p_ok, r_ok) = score_grpo_completion(
        &GrpoVerifierKind::ExactSubstring("impedance".to_owned()),
        &suite,
        "acoustic impedance is rho * c",
        1.0,
        4,
        0.25,
    );
    assert!(p_ok && r_ok > 1.0);

    // Stage-1 distillation reduces loss.
    let mut base = CausalLmConfig::tiny_scratch(ByteTokenizer.vocab_size());
    base.num_hidden_layers = 4;
    base.max_position_embeddings = 128;
    let teacher = CausalLm::<f32, MoiraiBackend>::new(base.clone(), 42).unwrap();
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
    let mut model = LoopedCausalLm::<f32, MoiraiBackend>::from_causal_lm(
        &teacher,
        cfg,
        LoopInitStrategy::LayerAverage,
        4,
        9,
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
        8,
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
    let mut last_loss = m1.total_loss;
    for _ in 0..7 {
        let m = trainer
            .train_step(&mut model, &sample, None, None, None)
            .unwrap();
        last_loss = m.total_loss;
    }
    assert!(
        last_loss < m1.total_loss,
        "expected looped distill loss to decrease: start={} end={last_loss}",
        m1.total_loss
    );

    // Stage-2 GRPO step executes cleanly on CPU.
    let mut tok_base = model.config.clone();
    tok_base.base.vocab_size = ByteTokenizer.vocab_size();
    tok_base.base.max_position_embeddings = 128;
    let mut grpo_model = LoopedCausalLm::<f32, MoiraiBackend>::new(tok_base, 2, 77).unwrap();
    let mut grpo = GrpoTrainer::new(
        &grpo_model,
        GrpoConfig {
            group_size: 2,
            max_new_tokens: 6,
            lr: 1e-4,
            ..GrpoConfig::default()
        },
        55,
    )
    .unwrap();
    let prompt = GrpoPrompt {
        id: "think".to_owned(),
        prompt: "hi".to_owned(),
        domain: "test".to_owned(),
        verifier: GrpoVerifierKind::BalancedThink,
    };
    let (gm, rollouts) = grpo
        .train_step(&mut grpo_model, None, &ByteTokenizer, &prompt, &[])
        .unwrap();
    assert_eq!(rollouts.len(), 2);
    assert!(gm.mean_kl.is_finite());
    assert!(gm.policy_loss.is_finite());
}

#[test]
fn cli_loop_distill_scratch_smoke() {
    let bin = env!("CARGO_BIN_EXE_coeus-llm");
    let out = std::process::Command::new(bin)
        .args([
            "loop-distill",
            "--scratch",
            "--device",
            "cpu",
            "--prelude",
            "1",
            "--core-blocks",
            "1",
            "--loops",
            "3",
            "--coda",
            "1",
            "--shared-kv",
            "--lora-rank",
            "2",
            "--distill-steps",
            "2",
            "--grpo-steps",
            "1",
            "--group-size",
            "2",
            "--max-new-tokens",
            "8",
        ])
        .output()
        .expect("spawn coeus-llm loop-distill");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "loop-distill failed:\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(stdout.contains("LoopedCausalLm (cpu)"));
    assert!(stdout.contains("Stage 1: Distillation"));
    assert!(stdout.contains("Stage 2: GRPO"));
}

#[test]
fn grpo_deterministic_opposite_logprob_deltas_and_reference_kl() {
    use coeus_llm::continual::eval::AnswerEvalSuite;
    use coeus_llm::distill::{score_grpo_completion, GrpoConfig, GrpoTrainer, GrpoVerifierKind};
    use coeus_llm::{LoopedCausalLm, LoopedConfig, ModConfig, MolConfig};

    // BalancedThink requires actual <think>...</think> tags; efficiency bonus gated on avg_loops >= 1.0.
    let suite = AnswerEvalSuite::atlas_default();
    assert!(
        !score_grpo_completion(
            &GrpoVerifierKind::BalancedThink,
            &suite,
            "plain answer",
            1.5,
            4,
            0.2
        )
        .0
    );
    assert!(
        score_grpo_completion(
            &GrpoVerifierKind::BalancedThink,
            &suite,
            "<think>ok</think>final",
            2.0,
            4,
            0.2
        )
        .0
    );
    let (ok_zero, r_zero) = score_grpo_completion(
        &GrpoVerifierKind::ExactSubstring("ok".to_owned()),
        &suite,
        "ok",
        0.0,
        4,
        0.5,
    );
    assert!(
        ok_zero && (r_zero - 1.0).abs() < 1e-12,
        "efficiency bonus must not fire when avg_loops < 1.0"
    );

    let mut base = CausalLmConfig::tiny_scratch(ByteTokenizer.vocab_size());
    base.num_hidden_layers = 4;
    base.max_position_embeddings = 64;
    let cfg = LoopedConfig {
        base,
        prelude_layers: 1,
        core_blocks: 1,
        num_loops: 3,
        coda_layers: 1,
        shared_kv_across_loops: true,
        use_prelude_injection: true,
        log_length_scale_alpha: 0.0,
        rope_table_cap: 64,
        mol: MolConfig {
            enabled: true,
            target_avg_loops: 2.0,
            budget_loss_weight: 0.01,
            exit_threshold: 0.85,
            min_loops: 1,
            ..MolConfig::default()
        },
        mod_cfg: ModConfig::default(),
        moh: None,
        moe: None,
        moe_upcycle: coeus_nn::MoeUpcycleStrategy::ReZeroShared,
    };
    let mut model = LoopedCausalLm::<f32, MoiraiBackend>::new(cfg, 2, 101).unwrap();
    let ref_lm = model.clone();

    let seq_bad = vec![1_usize, 2, 3, 4, 5, 6];
    let seq_good = vec![1_usize, 2, 3, 10, 11, 12];
    let prompt_len = 3;

    let bad_before = GrpoTrainer::mean_completion_logprob(&model, &seq_bad, prompt_len).unwrap();
    let good_before = GrpoTrainer::mean_completion_logprob(&model, &seq_good, prompt_len).unwrap();

    let mut trainer = GrpoTrainer::new(
        &model,
        GrpoConfig {
            group_size: 2,
            kl_beta: 0.04,
            clip_eps: 0.2,
            lr: 5e-3,
            mol_budget_weight: 0.0,
            ..GrpoConfig::default()
        },
        7,
    )
    .unwrap();

    let (m1, _) = trainer
        .apply_group_step(
            &mut model,
            Some(&ref_lm),
            &[seq_bad.clone(), seq_good.clone()],
            prompt_len,
            &[0.0, 1.0],
            &[false, true],
            &[2.0, 2.0],
        )
        .unwrap();
    assert!(m1.grad_norm > 0.0 && m1.grad_norm.is_finite());

    let bad_after = GrpoTrainer::mean_completion_logprob(&model, &seq_bad, prompt_len).unwrap();
    let good_after = GrpoTrainer::mean_completion_logprob(&model, &seq_good, prompt_len).unwrap();
    assert!(
        good_after > good_before,
        "A>0 must increase completion logprob: {good_before} -> {good_after}"
    );
    assert!(
        bad_after < bad_before,
        "A<0 must decrease completion logprob: {bad_before} -> {bad_after}"
    );

    // Step 2 against frozen ref_lm must report strictly positive finite mean_kl.
    let (m2, _) = trainer
        .apply_group_step(
            &mut model,
            Some(&ref_lm),
            &[seq_bad, seq_good],
            prompt_len,
            &[0.0, 1.0],
            &[false, true],
            &[2.0, 2.0],
        )
        .unwrap();
    assert!(
        m2.mean_kl > 0.0 && m2.mean_kl.is_finite(),
        "expected positive finite mean_kl against frozen ref_lm, got {}",
        m2.mean_kl
    );
}

#[test]
fn looped_batch2_mod_non_shared_kv_mol_grads_and_chunked_mod_beyond_cap() {
    use coeus_llm::distill::hidden::HiddenDistillProjectors;
    use coeus_llm::{
        LoopedCausalLm, LoopedConfig, LoopedDistillSample, LoopedDistillTrainer, ModConfig,
        MolConfig,
    };

    let mut base = CausalLmConfig::tiny_scratch(ByteTokenizer.vocab_size());
    base.num_hidden_layers = 4;
    base.max_position_embeddings = 128;

    // 1. batch=2 MoD causality + backward (verifies Blocker #1 fix).
    let cfg_b2 = LoopedConfig {
        base: base.clone(),
        prelude_layers: 1,
        core_blocks: 1,
        num_loops: 3,
        coda_layers: 1,
        shared_kv_across_loops: true,
        use_prelude_injection: true,
        log_length_scale_alpha: 0.05,
        rope_table_cap: 16,
        mol: MolConfig {
            enabled: true,
            target_avg_loops: 2.0,
            budget_loss_weight: 0.1,
            exit_threshold: 0.5,
            min_loops: 2,
            ..MolConfig::default()
        },
        mod_cfg: ModConfig {
            enabled: true,
            capacity_ratio: 0.5,
            min_seq_len: 4,
            aux_loss_weight: 0.05,
            ..ModConfig::default()
        },
        moh: None,
        moe: None,
        moe_upcycle: coeus_nn::MoeUpcycleStrategy::ReZeroShared,
    };
    let mut model = LoopedCausalLm::<f32, MoiraiBackend>::new(cfg_b2, 2, 13).unwrap();
    assert_eq!(
        model.mol_halting_gates.len(),
        model.config.num_loops - 1,
        "dead final halting gate must not be allocated"
    );
    let ids_a = [
        1_usize, 2, 3, 4, 5, 6, // row 0
        7, 8, 9, 10, 11, 12, // row 1
    ];
    let ids_b = [
        1_usize, 2, 3, 4, 5, 99, // perturb ONLY row 0 final token
        7, 8, 9, 10, 11, 12, // row 1 untouched
    ];
    // 1a. Strict batch-row isolation with active random MoD routers:
    // perturbing row 0 token 5 must NEVER leak into ANY token of row 1.
    let oa = model
        .forward_with_hidden_taps_and_aux(&ids_a, 2, 0, None)
        .unwrap();
    let ob = model
        .forward_with_hidden_taps_and_aux(&ids_b, 2, 0, None)
        .unwrap();
    assert!(oa.mod_tokens_skipped_pct > 0.0);
    let va = oa.hidden.tensor.to_vec().unwrap();
    let vb = ob.hidden.tensor.to_vec().unwrap();
    let d = base.hidden_size;
    for t in 6..12 {
        for c in 0..d {
            assert!(
                (va[t * d + c] - vb[t * d + c]).abs() < 1e-5,
                "row 1 leaked from row 0 at t={t}"
            );
        }
    }
    // 1b. Exact causal attention invariance across MoD loops under fixed selection
    // (zero router weights yield deterministic top-cap=[0,1,2] independent of t=5;
    // perturbing t=5 must produce exact <1e-5 diff at all prefix tokens t<5).
    {
        let saved_w = model.mod_routers[0].weight.clone();
        model.mod_routers[0].weight = coeus_autograd::Var::new(
            coeus_tensor::Tensor::zeros_on([1, d], &MoiraiBackend).unwrap(),
            true,
        )
        .unwrap();
        let oac = model
            .forward_with_hidden_taps_and_aux(&ids_a, 2, 0, None)
            .unwrap();
        let obc = model
            .forward_with_hidden_taps_and_aux(&ids_b, 2, 0, None)
            .unwrap();
        let vac = oac.hidden.tensor.to_vec().unwrap();
        let vbc = obc.hidden.tensor.to_vec().unwrap();
        for t in 0..5 {
            for c in 0..d {
                let diff = (vac[t * d + c] - vbc[t * d + c]).abs();
                assert!(
                    diff < 1e-5,
                    "row 0 prefix t={t} c={c} diff={diff} (causal attention leak)"
                );
            }
        }
        model.mod_routers[0].weight = saved_w;
    }
    // mol_budget_loss must produce non-zero gradients on mol_halting_gates and core.
    oa.mol_budget_loss.backward().unwrap();
    let g_gate = model.mol_halting_gates[0].weight.grad().unwrap();
    let gg_norm: f32 = g_gate
        .to_vec()
        .unwrap()
        .iter()
        .map(|v| v * v)
        .sum::<f32>()
        .sqrt();
    assert!(
        gg_norm > 0.0 && gg_norm.is_finite(),
        "mol gate grad norm={gg_norm}"
    );
    let g_core = model.core[0].self_attn.q_proj.weight.grad().unwrap();
    let gc_norm: f32 = g_core
        .to_vec()
        .unwrap()
        .iter()
        .map(|v| v * v)
        .sum::<f32>()
        .sqrt();
    assert!(
        gc_norm > 0.0 && gc_norm.is_finite(),
        "core grad norm={gc_norm}"
    );

    // Hard decode honors min_loops = 2 even with high gate-0 bias.
    let high_b = coeus_tensor::Tensor::full_on([1], 8.0_f32, &MoiraiBackend).unwrap();
    model.mol_halting_gates[0].bias = Some(coeus_autograd::Var::new(high_b, true).unwrap());
    let dec = model
        .generate_with_metrics(
            &[1, 2, 3, 4],
            &GenerationConfig {
                max_new_tokens: 4,
                temperature: 0.0,
                top_k: 0,
                top_p: 1.0,
                min_p: 0.0,
                repetition_penalty: 1.0,
                seed: 1,
                stop_token_ids: Vec::new(),
            },
            4,
        )
        .unwrap();
    assert!(dec.avg_loops_per_token >= 2.0);
    assert_eq!(dec.loop_exit_histogram[0], 0);

    // 2. prefill_chunked error guards + MoD across chunk boundaries past rope_table_cap (16).
    let mut caches = model.allocate_kv_caches();
    assert!(model.prefill_chunked(&[], 4, &mut caches).is_err());
    assert!(model.prefill_chunked(&[1, 2], 0, &mut caches).is_err());
    let long_ids: Vec<usize> = (1..=22).collect();
    let h_long = model.prefill_chunked(&long_ids, 6, &mut caches).unwrap();
    assert!(h_long
        .tensor
        .to_vec()
        .unwrap()
        .iter()
        .all(|v| v.is_finite()));

    // 3. shared_kv_across_loops = false allocates distinct caches per (loop, block).
    let mut cfg_noshare = model.config.clone();
    cfg_noshare.shared_kv_across_loops = false;
    let m_noshare = LoopedCausalLm::<f32, MoiraiBackend>::new(cfg_noshare, 2, 31).unwrap();
    let ns_caches = m_noshare.allocate_kv_caches();
    // prelude (1) + num_loops (3) * core_blocks (1) + coda (1) = 5 caches.
    assert_eq!(ns_caches.len(), 5);
    let stats_ns = m_noshare.memory_stats(None);
    assert_eq!(stats_ns.unique_kv_caches, 5);

    // 4. LoopedDistillTrainer with freeze/unfreeze + teacher_logits + anchor_logits + teacher_hidden_taps.
    model.freeze_core_for_adapter_stage().unwrap();
    let frozen_count = model.trainable_named_parameters().len();
    model.unfreeze_core().unwrap();
    let full_count = model.trainable_named_parameters().len();
    assert!(full_count > frozen_count);

    let seq = [1_usize, 2, 3, 4, 5, 6];
    let sample = LoopedDistillSample {
        input_ids: seq.to_vec(),
        target_ids: vec![2, 3, 4, 5, 6, 7],
        assistant_mask: vec![false, true, true, true, true, true],
        teacher_top_ids: None,
        teacher_top_logprobs: None,
        top_k: 0,
        anchor_top_ids: None,
        anchor_top_logprobs: None,
        anchor_top_k: 0,
    };
    let t_logits =
        coeus_tensor::Tensor::zeros_on([seq.len(), base.vocab_size], &MoiraiBackend).unwrap();
    let t_tap = coeus_tensor::Tensor::ones_on([1, seq.len(), d], &MoiraiBackend).unwrap();
    let projs = HiddenDistillProjectors::new(1, d, d, 5).unwrap();
    let mut trainer = LoopedDistillTrainer::new_with_projectors(
        &model,
        1e-3,
        0.0,
        1.0,
        1,
        4,
        HybridDistillationConfig {
            ce_weight: 0.5,
            kd_weight: 0.25,
            anchor_kl_weight: 0.25,
            ..HybridDistillationConfig::default()
        },
        0.1,
        Some(projs),
    )
    .unwrap();
    let step_m = trainer
        .train_step(
            &mut model,
            &sample,
            Some(&t_logits),
            Some(&[t_tap]),
            Some(&t_logits),
        )
        .unwrap();
    assert!(step_m.total_loss.is_finite() && step_m.grad_norm.is_finite());

    // Cross-dimension hidden distillation without upfront projectors returns explicit error.
    let bad_tap = coeus_tensor::Tensor::ones_on([1, seq.len(), d + 4], &MoiraiBackend).unwrap();
    assert!(trainer
        .train_step(&mut model, &sample, None, Some(&[bad_tap]), None)
        .is_err());
}

#[test]
fn looped_freeze_embeddings_chunked_kd_and_single_token_decode_parity() {
    use coeus_llm::distill::hidden::HiddenDistillProjectors;
    use coeus_llm::{
        LoopedCausalLm, LoopedConfig, LoopedDistillSample, LoopedDistillTrainer, ModConfig,
        MolConfig,
    };

    let mut base = CausalLmConfig::tiny_scratch(ByteTokenizer.vocab_size());
    base.hidden_size = 32;
    base.intermediate_size = 64;
    base.num_attention_heads = 4;
    base.num_key_value_heads = 2;
    base.head_dim = 8;
    base.num_hidden_layers = 4;
    base.max_position_embeddings = 128;
    base.tie_word_embeddings = true;

    let looped_cfg = LoopedConfig {
        base: base.clone(),
        prelude_layers: 1,
        core_blocks: 1,
        num_loops: 3,
        coda_layers: 1,
        shared_kv_across_loops: true,
        use_prelude_injection: true,
        log_length_scale_alpha: 0.1,
        rope_table_cap: 32,
        mol: MolConfig {
            enabled: true,
            target_avg_loops: 2.0,
            budget_loss_weight: 0.05,
            exit_threshold: 1.0,
            min_loops: 1,
            ..MolConfig::default()
        },
        mod_cfg: ModConfig {
            enabled: false,
            capacity_ratio: 1.0,
            min_seq_len: 8,
            aux_loss_weight: 0.0,
            ..ModConfig::default()
        },
        moh: None,
        moe: None,
        moe_upcycle: coeus_nn::MoeUpcycleStrategy::ReZeroShared,
    };
    let mut model = LoopedCausalLm::<f32, MoiraiBackend>::new(looped_cfg, 4, 17).unwrap();

    // Verify freeze_embeddings excludes embed_tokens while keeping blocks trainable,
    // and unfreeze_transformer_blocks keeps embed_tokens frozen.
    let all_count = model.trainable_named_parameters().len();
    model.freeze_embeddings().unwrap();
    let no_emb_names: Vec<String> = model
        .trainable_named_parameters()
        .into_iter()
        .map(|p| p.name)
        .collect();
    assert!(!no_emb_names
        .iter()
        .any(|n| n == "model.embed_tokens.weight"));
    assert_eq!(no_emb_names.len() + 1, all_count);

    model.freeze_core_for_adapter_stage().unwrap();
    let adapter_only_count = model.trainable_named_parameters().len();
    assert!(adapter_only_count < no_emb_names.len());
    model.unfreeze_transformer_blocks().unwrap();
    let unfrozen_names: Vec<String> = model
        .trainable_named_parameters()
        .into_iter()
        .map(|p| p.name)
        .collect();
    assert!(!unfrozen_names
        .iter()
        .any(|n| n == "model.embed_tokens.weight"));
    assert_eq!(unfrozen_names.len(), no_emb_names.len());

    // Verify single-token decode fast path matches full forward_logits on last position
    // when soft MoL averaging is disabled (both execute full depth `num_loops`).
    let prev_mol = model.config.mol.enabled;
    model.config.mol.enabled = false;
    let prompt = [2_usize, 5, 9, 14];
    let full_logits = {
        let _ng = coeus_autograd::no_grad_guard();
        model.forward_logits(&prompt, 1).unwrap()
    };
    let mut caches = model.allocate_kv_caches();
    {
        let _ng = coeus_autograd::no_grad_guard();
        let _ = model.prefill_chunked(&prompt[..3], 3, &mut caches).unwrap();
        let (h_dec, loops) = model
            .forward_decode_single_token(prompt[3], 3, &mut caches)
            .unwrap();
        assert_eq!(loops, 3);
        let l_dec = model.project_lm_head(&h_dec).unwrap();
        let v_dec = l_dec.tensor.to_vec().unwrap();
        let v_full = full_logits.tensor.to_vec().unwrap();
        let v_off = 3 * base.vocab_size;
        let max_diff = v_dec
            .iter()
            .zip(&v_full[v_off..v_off + base.vocab_size])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_diff < 1e-4,
            "single-token decode parity max_diff={max_diff}"
        );
    }
    model.config.mol.enabled = prev_mol;

    // Verify chunked sparse top-K KD + hidden taps reduces loss cleanly.
    let seq = [1_usize, 2, 3, 4, 5, 6];
    let k = 4_usize;
    let mut top_ids = Vec::with_capacity(seq.len() * k);
    let mut top_lps = Vec::with_capacity(seq.len() * k);
    for t in 0..seq.len() {
        for j in 0..k {
            top_ids.push(((t + j + 1) % base.vocab_size) as u32);
            top_lps.push(-0.5_f32 - j as f32 * 0.5);
        }
    }
    let sample = LoopedDistillSample {
        input_ids: seq.to_vec(),
        target_ids: vec![2, 3, 4, 5, 6, 7],
        assistant_mask: vec![false, true, true, true, true, true],
        teacher_top_ids: Some(top_ids),
        teacher_top_logprobs: Some(top_lps),
        top_k: k,
        anchor_top_ids: None,
        anchor_top_logprobs: None,
        anchor_top_k: 0,
    };
    let t_tap =
        coeus_tensor::Tensor::ones_on([1, seq.len(), base.hidden_size], &MoiraiBackend).unwrap();
    let projs = HiddenDistillProjectors::new(1, base.hidden_size, base.hidden_size, 9).unwrap();
    let mut trainer = LoopedDistillTrainer::new_with_projectors(
        &model,
        3e-3,
        0.0,
        1.0,
        1,
        8,
        HybridDistillationConfig {
            ce_weight: 0.5,
            kd_weight: 0.5,
            anchor_kl_weight: 0.0,
            ..HybridDistillationConfig::default()
        },
        0.2,
        Some(projs),
    )
    .unwrap();
    let mut first_loss = 0.0_f64;
    let mut last_loss = 0.0_f64;
    for i in 0..6 {
        let m = trainer
            .train_step(
                &mut model,
                &sample,
                None,
                Some(std::slice::from_ref(&t_tap)),
                None,
            )
            .unwrap();
        assert!(m.total_loss.is_finite() && m.grad_norm.is_finite());
        if i == 0 {
            first_loss = m.total_loss;
        }
        last_loss = m.total_loss;
    }
    assert!(
        last_loss < first_loss,
        "expected chunked sparse KD loss decrease: {first_loss:.4} -> {last_loss:.4}"
    );
}

#[test]
fn looped_multichunk_grad_parity_error_guards_untied_freeze_and_rezero_mol_decode() {
    use coeus_llm::{
        CausalLm, LoopInitStrategy, LoopedCausalLm, LoopedConfig, LoopedDistillSample,
        LoopedDistillTrainer, ModConfig, MolConfig,
    };

    let mut base = CausalLmConfig::tiny_scratch(ByteTokenizer.vocab_size());
    base.hidden_size = 32;
    base.intermediate_size = 64;
    base.num_attention_heads = 4;
    base.num_key_value_heads = 2;
    base.head_dim = 8;
    base.num_hidden_layers = 4;
    base.max_position_embeddings = 128;
    base.tie_word_embeddings = false;

    let looped_cfg = LoopedConfig {
        base: base.clone(),
        prelude_layers: 1,
        core_blocks: 1,
        num_loops: 3,
        coda_layers: 1,
        shared_kv_across_loops: true,
        use_prelude_injection: true,
        log_length_scale_alpha: 0.1,
        rope_table_cap: 32,
        mol: MolConfig {
            enabled: true,
            target_avg_loops: 2.0,
            budget_loss_weight: 0.05,
            exit_threshold: 0.99,
            min_loops: 1,
            ..MolConfig::default()
        },
        mod_cfg: ModConfig::default(),
        moh: None,
        moe: None,
        moe_upcycle: coeus_nn::MoeUpcycleStrategy::ReZeroShared,
    };

    // 1. ReZero warm-start on `from_causal_lm`: loop 0 = 1.0, loops >= 1 = 0.0.
    let teacher = CausalLm::<f32, MoiraiBackend>::new(base.clone(), 42).unwrap();
    let mut m_chunk = LoopedCausalLm::<f32, MoiraiBackend>::from_causal_lm(
        &teacher,
        looped_cfg.clone(),
        LoopInitStrategy::StridedFirst,
        2,
        13,
    )
    .unwrap();
    assert!(
        (m_chunk.loop_adapters[0][0]
            .residual_scale
            .tensor
            .to_vec()
            .unwrap()[0]
            - 1.0)
            .abs()
            < 1e-6
    );
    assert!(
        m_chunk.loop_adapters[1][0]
            .residual_scale
            .tensor
            .to_vec()
            .unwrap()[0]
            .abs()
            < 1e-6
    );
    assert!(
        m_chunk.loop_adapters[2][0]
            .residual_scale
            .tensor
            .to_vec()
            .unwrap()[0]
            .abs()
            < 1e-6
    );

    // 2. Untied `freeze_embeddings()` excludes both `embed_tokens.weight` and `lm_head.weight`.
    m_chunk.freeze_embeddings().unwrap();
    let names: Vec<String> = m_chunk
        .trainable_named_parameters()
        .into_iter()
        .map(|p| p.name)
        .collect();
    assert!(!names.iter().any(|n| n == "model.embed_tokens.weight"));
    assert!(!names.iter().any(|n| n == "lm_head.weight"));
    let mut m_ref = m_chunk.clone();

    // 3. Multi-chunk (`max_lm_head_chunk_tokens = 2`, seq = 6 -> 3 chunks with an all-false
    //    middle chunk) matches unchunked (`64`) loss AND parameter gradients!
    let seq = [1_usize, 2, 3, 4, 5, 6];
    let mask = vec![true, true, false, false, true, true];
    let k = 4_usize;
    let mut top_ids = Vec::with_capacity(seq.len() * k);
    let mut top_lps = Vec::with_capacity(seq.len() * k);
    for t in 0..seq.len() {
        for j in 0..k {
            top_ids.push(((t + j + 1) % base.vocab_size) as u32);
            top_lps.push(-0.5_f32 - j as f32 * 0.4);
        }
    }
    let sample_sparse = LoopedDistillSample {
        input_ids: seq.to_vec(),
        target_ids: vec![2, 3, 4, 5, 6, 7],
        assistant_mask: mask.clone(),
        teacher_top_ids: Some(top_ids),
        teacher_top_logprobs: Some(top_lps),
        top_k: k,
        anchor_top_ids: None,
        anchor_top_logprobs: None,
        anchor_top_k: 0,
    };
    let dense_t =
        coeus_tensor::Tensor::zeros_on([seq.len(), base.vocab_size], &MoiraiBackend).unwrap();
    let loss_cfg = HybridDistillationConfig {
        ce_weight: 0.5,
        kd_weight: 0.25,
        anchor_kl_weight: 0.25,
        ..HybridDistillationConfig::default()
    };
    let mut tr_chunk =
        LoopedDistillTrainer::new(&m_chunk, 1e-3, 0.0, 1.0, 1, 4, loss_cfg.clone(), 0.0).unwrap();
    tr_chunk.max_lm_head_chunk_tokens = 2;
    let mut tr_ref =
        LoopedDistillTrainer::new(&m_ref, 1e-3, 0.0, 1.0, 1, 4, loss_cfg.clone(), 0.0).unwrap();
    tr_ref.max_lm_head_chunk_tokens = 64;

    let mc = tr_chunk
        .train_step(
            &mut m_chunk,
            &sample_sparse,
            Some(&dense_t),
            None,
            Some(&dense_t),
        )
        .unwrap();
    let mr = tr_ref
        .train_step(
            &mut m_ref,
            &sample_sparse,
            Some(&dense_t),
            None,
            Some(&dense_t),
        )
        .unwrap();
    assert!(
        (mc.total_loss - mr.total_loss).abs() < 1e-4,
        "chunked vs unchunked loss mismatch: {} vs {}",
        mc.total_loss,
        mr.total_loss
    );
    assert!(
        (mc.grad_norm - mr.grad_norm).abs() < 1e-3,
        "chunked vs unchunked grad_norm mismatch: {} vs {}",
        mc.grad_norm,
        mr.grad_norm
    );

    // Sparse top-K multi-chunk parity (no dense teacher_logits).
    let mut mc_sp = m_chunk.clone();
    let mut mr_sp = m_chunk.clone();
    let mut tc_sp =
        LoopedDistillTrainer::new(&mc_sp, 1e-3, 0.0, 1.0, 1, 4, loss_cfg.clone(), 0.0).unwrap();
    tc_sp.max_lm_head_chunk_tokens = 2;
    let mut tr_sp = LoopedDistillTrainer::new(&mr_sp, 1e-3, 0.0, 1.0, 1, 4, loss_cfg, 0.0).unwrap();
    tr_sp.max_lm_head_chunk_tokens = 64;
    let mcs = tc_sp
        .train_step(&mut mc_sp, &sample_sparse, None, None, Some(&dense_t))
        .unwrap();
    let mrs = tr_sp
        .train_step(&mut mr_sp, &sample_sparse, None, None, Some(&dense_t))
        .unwrap();
    assert!(
        (mcs.total_loss - mrs.total_loss).abs() < 1e-4,
        "sparse chunked loss mismatch: {} vs {}",
        mcs.total_loss,
        mrs.total_loss
    );
    assert!(
        (mcs.grad_norm - mrs.grad_norm).abs() < 1e-3,
        "sparse chunked grad_norm mismatch: {} vs {}",
        mcs.grad_norm,
        mrs.grad_norm
    );

    // 4. `total_active == 0` succeeds without NaN.
    let zero_mask_sample = LoopedDistillSample {
        assistant_mask: vec![false; seq.len()],
        ..sample_sparse.clone()
    };
    let mz = tr_chunk
        .train_step(&mut m_chunk, &zero_mask_sample, None, None, None)
        .unwrap();
    assert!(mz.total_loss.is_finite() && mz.grad_norm.is_finite());

    // 5. Malformed teacher_logits / anchor_logits / sparse top-K lengths return Err (no panic).
    let bad_dense =
        coeus_tensor::Tensor::zeros_on([seq.len() - 1, base.vocab_size], &MoiraiBackend).unwrap();
    assert!(tr_chunk
        .train_step(&mut m_chunk, &sample_sparse, Some(&bad_dense), None, None)
        .is_err());
    assert!(tr_chunk
        .train_step(&mut m_chunk, &sample_sparse, None, None, Some(&bad_dense))
        .is_err());
    let bad_sparse = LoopedDistillSample {
        teacher_top_ids: Some(vec![0u32; 3]),
        ..sample_sparse
    };
    assert!(tr_chunk
        .train_step(&mut m_chunk, &bad_sparse, None, None, None)
        .is_err());

    // 6. `forward_decode_single_token` guards (grad-enabled, bad tok, wrong cache len)
    //    plus `mol.enabled = true`, `shared_kv = false`, and `use_prelude_injection = false`.
    let mut caches = m_chunk.allocate_kv_caches();
    assert!(m_chunk
        .forward_decode_single_token(1, 0, &mut caches)
        .is_err()); // grad enabled
    {
        let _ng = coeus_autograd::no_grad_guard();
        assert!(m_chunk
            .forward_decode_single_token(base.vocab_size, 0, &mut caches)
            .is_err());
        assert!(m_chunk
            .forward_decode_single_token(1, 0, &mut caches[..1])
            .is_err());
        let (h_mol, l_mol) = m_chunk
            .forward_decode_single_token(1, 0, &mut caches)
            .unwrap();
        assert!((1..=3).contains(&l_mol));
        assert!(h_mol.tensor.to_vec().unwrap().iter().all(|v| v.is_finite()));
    }
    let mut alt_cfg = looped_cfg;
    alt_cfg.shared_kv_across_loops = false;
    alt_cfg.use_prelude_injection = false;
    alt_cfg.mol.exit_threshold = 1.0;
    let m_alt = LoopedCausalLm::<f32, MoiraiBackend>::new(alt_cfg, 2, 19).unwrap();
    let mut alt_caches = m_alt.allocate_kv_caches();
    {
        let _ng = coeus_autograd::no_grad_guard();
        let (h_alt, l_alt) = m_alt
            .forward_decode_single_token(2, 0, &mut alt_caches)
            .unwrap();
        assert_eq!(l_alt, 3);
        assert!(h_alt.tensor.to_vec().unwrap().iter().all(|v| v.is_finite()));
    }
}

#[test]
fn looped_moh_and_moe_stability_distill_bias_update_and_decode_parity() {
    use coeus_llm::{
        LoopInitStrategy, LoopedCausalLm, LoopedConfig, LoopedDistillSample, LoopedDistillTrainer,
        ModConfig, MolConfig,
    };
    use coeus_nn::{MixtureOfHeadsConfig, MoeConfig, MoeUpcycleStrategy};

    let mut base = CausalLmConfig::tiny_scratch(64);
    base.hidden_size = 32;
    base.intermediate_size = 64;
    base.num_hidden_layers = 4;
    base.num_attention_heads = 8;
    base.num_key_value_heads = 4;
    base.head_dim = 4;
    base.max_position_embeddings = 128;
    base.bos_token_id = None;
    base.pad_token_id = None;
    base.eos_token_id = Some(63);
    base.eos_token_ids = vec![63];

    let teacher = CausalLm::<f32, MoiraiBackend>::new(base.clone(), 101).unwrap();
    let mut moh_cfg = MixtureOfHeadsConfig::kv_grouped(4, 1, 1);
    moh_cfg.router.bias_update_rate = 0.01;
    let mut moe_cfg = MoeConfig::with_shared_expert(4, 2, 64, 32);
    moe_cfg.router.bias_update_rate = 0.01;

    let looped_cfg = LoopedConfig {
        base: base.clone(),
        prelude_layers: 1,
        core_blocks: 2,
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
            exit_threshold: 0.9,
            min_loops: 1,
            ..MolConfig::default()
        },
        mod_cfg: ModConfig::default(),
        moh: Some(moh_cfg),
        moe: Some(moe_cfg),
        moe_upcycle: MoeUpcycleStrategy::ReZeroShared,
    };

    let mut model = LoopedCausalLm::<f32, MoiraiBackend>::from_causal_lm(
        &teacher,
        looped_cfg,
        LoopInitStrategy::StridedFirst,
        4,
        202,
    )
    .unwrap();
    assert!(model.core[0].moh_gate.is_some());
    assert!(model.core[0].moe.is_some());

    let seq = vec![1usize, 5, 9, 13, 17, 21, 25, 29];
    let target = vec![5usize, 9, 13, 17, 21, 25, 29, 33];
    let mask = vec![true; seq.len()];
    let sample = LoopedDistillSample {
        input_ids: seq.clone(),
        target_ids: target,
        assistant_mask: mask,
        teacher_top_ids: None,
        teacher_top_logprobs: None,
        top_k: 0,
        anchor_top_ids: None,
        anchor_top_logprobs: None,
        anchor_top_k: 0,
    };

    let (logits0, aux0) = model.forward_logits_and_aux(&seq, 1).unwrap();
    assert_eq!(logits0.tensor.shape(), &[1, seq.len(), 64]);
    assert!(logits0
        .tensor
        .to_vec()
        .unwrap()
        .iter()
        .all(|v| v.is_finite()));
    assert!((aux0.moh_active_head_ratio - 0.5).abs() < 1e-9);
    assert!(aux0.moe_routing_entropy.is_finite() && aux0.moe_routing_entropy > 0.0);

    let mut trainer = LoopedDistillTrainer::new(
        &model,
        5e-3,
        0.01,
        1.0,
        1,
        8,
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
    let mut m_last = m1.clone();
    for _ in 0..5 {
        m_last = trainer
            .train_step(&mut model, &sample, None, None, None)
            .unwrap();
    }
    assert!(m1.total_loss.is_finite() && m_last.total_loss.is_finite());
    assert!(m1.moh_aux_loss >= 0.0 && m1.moe_aux_loss >= 0.0 && m1.router_z_loss >= 0.0);
    assert!(
        m_last.total_loss < m1.total_loss,
        "MoH+MoE Looped distillation must decrease loss: first={:.4}, last={:.4}",
        m1.total_loss,
        m_last.total_loss
    );

    let gen = model
        .generate_with_metrics(
            &seq[..4],
            &GenerationConfig {
                max_new_tokens: 6,
                temperature: 0.0,
                ..GenerationConfig::default()
            },
            4,
        )
        .unwrap();
    assert!(!gen.token_ids.is_empty() && gen.token_ids.len() <= 6);
    assert!(gen.avg_loops_per_token >= 1.0 && gen.avg_loops_per_token <= 3.0);
}

#[test]
fn looped_mod_with_moh_moe_aux_and_non_shared_kv_mol_decode_regressions() {
    use coeus_llm::{LoopedCausalLm, LoopedConfig, ModConfig, MolConfig};
    use coeus_nn::{MixtureOfHeadsConfig, MoeConfig, MoeUpcycleStrategy, RouterConfig};
    use coeus_tensor::Tensor;

    let mut base = CausalLmConfig::tiny_scratch(64);
    base.hidden_size = 32;
    base.intermediate_size = 64;
    base.num_hidden_layers = 2;
    base.num_attention_heads = 8;
    base.num_key_value_heads = 4;
    base.head_dim = 4;
    base.max_position_embeddings = 128;
    base.bos_token_id = None;
    base.pad_token_id = None;
    base.eos_token_id = Some(63);
    base.eos_token_ids = vec![63];
    // 1. MoD + MoH + SparseMoE simultaneously active across batch=1 and batch=2:
    //    core blocks MUST emit MoH/MoE aux losses, Z-loss, loop-averaged slot loads,
    //    and non-zero router gradients (regression for MoD dropping BlockRoutingAux).
    let moh_cfg = MixtureOfHeadsConfig::kv_grouped(base.num_key_value_heads, 1, 1);
    let moe_cfg = MoeConfig {
        num_shared_experts: 1,
        num_routed_experts: 4,
        top_k_experts: 2,
        shared_intermediate_size: base.intermediate_size,
        expert_intermediate_size: 16,
        routed_scale_init: 0.5,
        router: RouterConfig::new(4, 2),
    };
    let cfg_mod = LoopedConfig {
        base: base.clone(),
        prelude_layers: 0,
        core_blocks: 1,
        num_loops: 3,
        coda_layers: 0,
        shared_kv_across_loops: true,
        use_prelude_injection: true,
        log_length_scale_alpha: 0.0,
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
            aux_loss_weight: 0.01,
            min_seq_len: 4,
            ..ModConfig::default()
        },
        moh: Some(moh_cfg),
        moe: Some(moe_cfg),
        moe_upcycle: MoeUpcycleStrategy::ReZeroShared,
    };

    for batch in [1usize, 2] {
        let model =
            LoopedCausalLm::<f32, MoiraiBackend>::new(cfg_mod.clone(), 0, 701 + batch as u64)
                .unwrap();
        let ids: Vec<usize> = (0..batch * 6).map(|i| 3 + (i % 19)).collect();
        let (logits, aux) = model.forward_logits_and_aux(&ids, batch).unwrap();
        assert!(aux.mod_tokens_skipped_pct > 0.0);
        let moh_l = aux.moh_aux_loss.tensor.as_slice()[0];
        let moe_l = aux.moe_aux_loss.tensor.as_slice()[0];
        let z_l = aux.router_z_loss.tensor.as_slice()[0];
        assert!(
            moh_l > 0.0 && moh_l.is_finite(),
            "batch={batch} moh_l={moh_l}"
        );
        assert!(
            moe_l > 0.0 && moe_l.is_finite(),
            "batch={batch} moe_l={moe_l}"
        );
        assert!(z_l >= 0.0 && z_l.is_finite(), "batch={batch} z_l={z_l}");
        let moh_loads = aux.moh_slot_loads[0]
            .as_ref()
            .expect("core MoH slot loads must be populated under MoD");
        let moe_loads = aux.moe_slot_loads[0]
            .as_ref()
            .expect("core MoE slot loads must be populated under MoD");
        assert!((moh_loads.iter().sum::<f64>() - 1.0).abs() < 1e-6);
        assert!((moe_loads.iter().sum::<f64>() - 1.0).abs() < 1e-6);

        let loss = coeus_autograd::mean(&logits).unwrap();
        let loss = coeus_autograd::add(&loss, &aux.moh_aux_loss).unwrap();
        let loss = coeus_autograd::add(&loss, &aux.moe_aux_loss).unwrap();
        let loss = coeus_autograd::add(&loss, &aux.router_z_loss).unwrap();
        loss.backward().unwrap();
        let moe_grad = model.core[0]
            .moe
            .as_ref()
            .unwrap()
            .router
            .gate
            .weight
            .grad()
            .expect("core MoE router must receive gradients under MoD");
        assert!(moe_grad.as_slice().iter().all(|v| v.is_finite()));
        assert!(moe_grad.as_slice().iter().any(|v| v.abs() > 1e-9));
    }

    // 2. Non-shared KV + MoL early exit threshold < 1.0 MUST NOT desynchronize
    //    per-loop KV caches during multi-step autoregressive decode!
    let mut cfg_unshared = cfg_mod;
    cfg_unshared.shared_kv_across_loops = false;
    cfg_unshared.mod_cfg.enabled = false;
    cfg_unshared.moh = None;
    cfg_unshared.moe = None;
    cfg_unshared.mol.exit_threshold = 0.45;
    let mut unshared = LoopedCausalLm::<f32, MoiraiBackend>::new(cfg_unshared, 0, 777).unwrap();
    // Bias gate 0 near threshold so step 0 would halt early if improperly allowed.
    if let Some(ref mut b) = unshared.mol_halting_gates[0].bias {
        b.tensor = Tensor::from_slice_on([1], &[0.5_f32], &MoiraiBackend::new()).unwrap();
    }
    let prompt = vec![3, 7, 11, 15];
    let gen_cfg = GenerationConfig {
        max_new_tokens: 6,
        temperature: 0.0,
        repetition_penalty: 1.0,
        stop_token_ids: vec![2],
        ..GenerationConfig::default()
    };
    let gen = unshared
        .generate_with_metrics(&prompt, &gen_cfg, 4)
        .unwrap();
    assert_eq!(gen.token_ids.len(), 6);
    // Verify step-by-step exact match with full forward pass (proving KV integrity).
    let mut seq = prompt;
    let vocab = base.vocab_size;
    for &tok in &gen.token_ids {
        let (l, _) = unshared.forward_logits_and_aux(&seq, 1).unwrap();
        let row = &l.tensor.as_slice()[(seq.len() - 1) * vocab..seq.len() * vocab];
        let argmax = row
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0;
        assert_eq!(tok, argmax);
        seq.push(tok);
    }
}

#[test]
fn cli_loop_distill_moh_moe_smoke_and_validation() {
    let bin = env!("CARGO_BIN_EXE_coeus-llm");

    // Valid scratch CPU run with MoH + SparseMoE enabled.
    let ok = std::process::Command::new(bin)
        .args([
            "loop-distill",
            "--scratch",
            "--device",
            "cpu",
            "--prelude",
            "1",
            "--core-blocks",
            "1",
            "--loops",
            "2",
            "--coda",
            "1",
            "--moh",
            "--moe",
            "--moe-experts",
            "2",
            "--moe-top-k",
            "1",
            "--distill-steps",
            "1",
            "--grpo-steps",
            "0",
            "--max-new-tokens",
            "4",
        ])
        .output()
        .expect("spawn coeus-llm loop-distill");
    let stdout = String::from_utf8_lossy(&ok.stdout);
    let stderr = String::from_utf8_lossy(&ok.stderr);
    assert!(
        ok.status.success(),
        "loop-distill --moh --moe failed: stdout={stdout} stderr={stderr}"
    );
    assert!(stdout.contains("moh=shared=1+top1"), "stdout={stdout}");
    assert!(stdout.contains("moe=shared=1("), "stdout={stdout}");
    assert!(stdout.contains("moh="), "stdout={stdout}");
    assert!(stdout.contains("Post-distill:"), "stdout={stdout}");

    // Quantized dtype on CPU must fail cleanly with a descriptive error.
    let bad = std::process::Command::new(bin)
        .args([
            "loop-distill",
            "--scratch",
            "--device",
            "cpu",
            "--dtype",
            "q4",
        ])
        .output()
        .expect("spawn coeus-llm loop-distill bad");
    assert!(!bad.status.success());
    let bad_err = String::from_utf8_lossy(&bad.stderr);
    assert!(bad_err.contains("--device metal"), "stderr={bad_err}");
}

#[test]
fn moh_moe_lora_mutual_exclusion_guards() {
    use coeus_nn::{MixtureOfHeadsConfig, MoeConfig, MoeUpcycleStrategy};

    let tok = ByteTokenizer;
    let mut cfg = CausalLmConfig::tiny_scratch(tok.vocab_size());
    cfg.num_hidden_layers = 2;
    cfg.max_position_embeddings = 32;

    // 1. Active LoRA rejects enable_moh and upcycle_mlp_to_moe.
    let mut lora_model = CausalLm::<f32, MoiraiBackend>::new(cfg.clone(), 701).unwrap();
    lora_model
        .inject_lora(&LoraConfig::default(), 702)
        .expect("inject_lora on dense model succeeds");
    let moh_cfg = MixtureOfHeadsConfig::kv_grouped(cfg.num_key_value_heads, 1, 1);
    let moe_cfg = MoeConfig::with_shared_expert(2, 1, cfg.intermediate_size, 64);
    assert!(lora_model.layers[0]
        .enable_moh(moh_cfg.clone(), 703)
        .expect_err("enable_moh on LoRA block must fail")
        .contains("LoRA"));
    assert!(lora_model.layers[0]
        .upcycle_mlp_to_moe(moe_cfg.clone(), MoeUpcycleStrategy::ReZeroShared, 704)
        .expect_err("upcycle_mlp_to_moe on LoRA block must fail")
        .contains("LoRA"));

    // 2. Active MoH or MoE rejects inject_lora on both DecoderBlock and CausalLm.
    let mut moh_model = CausalLm::<f32, MoiraiBackend>::new(cfg.clone(), 705).unwrap();
    moh_model.layers[0].enable_moh(moh_cfg, 706).unwrap();
    assert!(moh_model.layers[0]
        .inject_lora(&LoraConfig::default(), 0, 707)
        .is_err());
    assert!(moh_model
        .inject_lora(&LoraConfig::default(), 707)
        .expect_err("CausalLm::inject_lora with active MoH must fail")
        .contains("MoH or SparseMoe"));

    let mut moe_model = CausalLm::<f32, MoiraiBackend>::new(cfg, 708).unwrap();
    moe_model.layers[0]
        .upcycle_mlp_to_moe(moe_cfg, MoeUpcycleStrategy::ReZeroShared, 709)
        .unwrap();
    assert!(moe_model.layers[0]
        .inject_lora(&LoraConfig::default(), 0, 710)
        .is_err());
    assert!(moe_model
        .inject_lora(&LoraConfig::default(), 710)
        .expect_err("CausalLm::inject_lora with active MoE must fail")
        .contains("MoH or SparseMoe"));
}

#[test]
fn grpo_moh_moe_propagates_router_aux_and_updates_load_balance_bias() {
    use coeus_llm::distill::{GrpoConfig, GrpoTrainer};
    use coeus_llm::{LoopedCausalLm, LoopedConfig, ModConfig, MolConfig};
    use coeus_nn::{MixtureOfHeadsConfig, MoeConfig, MoeUpcycleStrategy};

    let tok = ByteTokenizer;
    let mut base = CausalLmConfig::tiny_scratch(tok.vocab_size());
    base.num_hidden_layers = 2;
    base.max_position_embeddings = 64;

    let mut moh_cfg = MixtureOfHeadsConfig::kv_grouped(base.num_key_value_heads, 0, 1);
    moh_cfg.router.bias_update_rate = 0.05;
    let mut moe_cfg = MoeConfig::with_shared_expert(4, 1, base.intermediate_size, 32);
    moe_cfg.router.bias_update_rate = 0.05;

    let lcfg = LoopedConfig {
        base,
        prelude_layers: 1,
        core_blocks: 1,
        num_loops: 2,
        coda_layers: 0,
        shared_kv_across_loops: true,
        use_prelude_injection: true,
        log_length_scale_alpha: 0.0,
        rope_table_cap: 64,
        mol: MolConfig {
            enabled: true,
            target_avg_loops: 1.5,
            budget_loss_weight: 0.02,
            exit_threshold: 0.85,
            min_loops: 1,
            ..MolConfig::default()
        },
        mod_cfg: ModConfig::default(),
        moh: Some(moh_cfg),
        moe: Some(moe_cfg),
        moe_upcycle: MoeUpcycleStrategy::ReZeroShared,
    };
    let mut model = LoopedCausalLm::<f32, MoiraiBackend>::new(lcfg, 4, 801).unwrap();
    let mut grpo = GrpoTrainer::new(
        &model,
        GrpoConfig {
            group_size: 2,
            kl_beta: 0.04,
            clip_eps: 0.2,
            max_new_tokens: 6,
            temperature: 0.8,
            mol_budget_weight: 0.02,
            loop_efficiency_bonus: 0.1,
            lr: 1e-3,
            grad_clip: 1.0,
            top_k_cap: 16,
        },
        802,
    )
    .unwrap();

    // Verify all initial load_balance_bias vectors are zero.
    let moe_bias_before = model.core[0]
        .moe
        .as_ref()
        .unwrap()
        .router
        .load_balance_bias
        .clone();
    assert!(moe_bias_before.iter().all(|&b| b == 0.0));

    let seqs = vec![vec![1, 65, 66, 67, 68, 69], vec![1, 65, 66, 70, 71, 72]];
    let (metrics, _) = grpo
        .apply_group_step(
            &mut model,
            None,
            &seqs,
            3,
            &[1.0, 0.0],
            &[true, false],
            &[1.5, 2.0],
        )
        .unwrap();
    assert!(metrics.policy_loss.is_finite());
    assert!(metrics.grad_norm.is_finite() && metrics.grad_norm > 0.0);

    // DeepSeek-V3 dynamic load-balance bias must update after the GRPO step!
    let moe_bias_after = &model.core[0].moe.as_ref().unwrap().router.load_balance_bias;
    let moh_bias_after = &model.core[0]
        .moh_gate
        .as_ref()
        .unwrap()
        .router
        .load_balance_bias;
    assert!(
        moe_bias_after.iter().any(|&b| b.abs() > 1e-6)
            || moh_bias_after.iter().any(|&b| b.abs() > 1e-6),
        "expected GRPO step to update MoH/MoE load_balance_bias: moe={moe_bias_after:?} moh={moh_bias_after:?}"
    );
}

#[test]
fn cycle16_sparse_anchor_kl_freeze_backbone_and_wave_eq_eval() {
    use coeus_llm::continual::eval::{score_answer_probe, AnswerEvalSuite};
    use coeus_llm::{
        LoopedCausalLm, LoopedConfig, LoopedDistillSample, LoopedDistillTrainer, ModConfig,
        MolConfig,
    };
    use coeus_nn::{MixtureOfHeadsConfig, MoeConfig, MoeUpcycleStrategy};

    // 1. `physics_wave_equation` probe accepts explicit `(r, t)` derivative notation.
    let suite = AnswerEvalSuite::atlas_default();
    let wave = suite
        .probes
        .iter()
        .find(|p| p.id == "physics_wave_equation")
        .expect("physics_wave_equation probe present");
    for ans in [
        "∇²p - (1/c^2) d^2p(r, t)/dt^2 = 0",
        "∇^2 p - (1/c_0^2) d²p(r,t)/dt² = 0",
        "∇²p - (1/c_0^2) d^2 p(r, t)/dt^2 = 0",
    ] {
        let (ok, _, why) = score_answer_probe(wave, ans);
        assert!(ok, "wave equation probe rejected '{ans}': {why:?}");
    }
    assert!(
        !score_answer_probe(wave, "∇²p - (1/c_0^2) = 0").0,
        "wave equation probe must reject missing time derivative"
    );

    // 2. `freeze_backbone_preserving_routing` freezes dense/shared weights while
    //    keeping MoH gate, MoE router + routed experts + routed_scale, and loop adapters trainable.
    let base = CausalLmConfig::tiny_scratch(259);
    let moh_cfg = MixtureOfHeadsConfig::kv_grouped(base.num_key_value_heads, 1, 1);
    let moe_cfg = MoeConfig::with_shared_expert(4, 2, base.intermediate_size, 32);
    let looped_cfg = LoopedConfig {
        base: base.clone(),
        prelude_layers: 1,
        core_blocks: 1,
        num_loops: 2,
        coda_layers: 0,
        shared_kv_across_loops: true,
        use_prelude_injection: true,
        log_length_scale_alpha: 0.0,
        rope_table_cap: 128,
        mol: MolConfig {
            enabled: false,
            target_avg_loops: 2.0,
            budget_loss_weight: 0.0,
            exit_threshold: 1.0,
            min_loops: 1,
            ..MolConfig::default()
        },
        mod_cfg: ModConfig::default(),
        moh: Some(moh_cfg),
        moe: Some(moe_cfg),
        moe_upcycle: MoeUpcycleStrategy::ReZeroShared,
    };
    let mut model = LoopedCausalLm::<f32, MoiraiBackend>::new(looped_cfg, 4, 707).unwrap();
    model.freeze_backbone_preserving_routing().unwrap();
    assert!(model.embed_tokens.weight.grad.is_none());
    assert!(model.prelude[0].self_attn.q_proj.weight.grad.is_none());
    assert!(model.core[0].self_attn.q_proj.weight.grad.is_none());
    assert!(model.core[0].input_layernorm.weight.grad.is_none());
    assert!(model.norm.weight.grad.is_none());
    if let Some(ref lm_head) = model.lm_head {
        assert!(lm_head.weight.grad.is_none());
    }
    for gate in &model.mol_halting_gates {
        assert!(gate.weight.grad.is_some());
        if let Some(ref bias) = gate.bias {
            assert!(bias.grad.is_some());
        }
    }
    let moe = model.core[0].moe.as_ref().unwrap();
    assert!(moe.shared_experts[0].gate_proj.weight.grad.is_none());
    assert!(moe.router.gate.weight.grad.is_some());
    assert!(moe.routed_experts[0].gate_proj.weight.grad.is_some());
    assert!(moe.routed_scale.grad.is_some());
    let moh = model.core[0].moh_gate.as_ref().unwrap();
    assert!(moh.router.gate.weight.grad.is_some());
    assert!(moh.routed_scale.grad.is_some());
    assert!(model.loop_adapters[0][0].residual_scale.grad.is_some());

    // 3. Sparse top-K anchor KL: finite loss/grad, and mismatched/invalid anchor inputs return Err.
    let seq = vec![1, 5, 9, 13, 17, 21];
    let k = 4usize;
    let mut a_ids = Vec::with_capacity(seq.len() * k);
    let mut a_lps = Vec::with_capacity(seq.len() * k);
    for t in 0..seq.len() {
        for j in 0..k {
            a_ids.push(((t + j + 2) % base.vocab_size) as u32);
            a_lps.push(-0.4_f32 - (j as f32) * 0.3);
        }
    }
    let sample = LoopedDistillSample {
        input_ids: seq.clone(),
        target_ids: vec![5, 9, 13, 17, 21, 25],
        assistant_mask: vec![false, true, true, true, true, true],
        teacher_top_ids: None,
        teacher_top_logprobs: None,
        top_k: 0,
        anchor_top_ids: Some(a_ids),
        anchor_top_logprobs: Some(a_lps),
        anchor_top_k: k,
    };
    let loss_cfg = HybridDistillationConfig {
        ce_weight: 0.0,
        kd_weight: 0.0,
        anchor_kl_weight: 0.5,
        ..HybridDistillationConfig::default()
    };
    let mut trainer =
        LoopedDistillTrainer::new(&model, 1e-3, 0.0, 1.0, 1, 4, loss_cfg, 0.0).unwrap();
    let m = trainer
        .train_step(&mut model, &sample, None, None, None)
        .unwrap();
    assert!(m.total_loss.is_finite() && m.grad_norm.is_finite() && m.grad_norm > 0.0);

    let bad_len = LoopedDistillSample {
        anchor_top_ids: Some(vec![0u32; 2]),
        ..sample.clone()
    };
    assert!(trainer
        .train_step(&mut model, &bad_len, None, None, None)
        .is_err());

    let bad_pair = LoopedDistillSample {
        anchor_top_logprobs: None,
        ..sample.clone()
    };
    assert!(trainer
        .train_step(&mut model, &bad_pair, None, None, None)
        .is_err());

    let bad_zero_k = LoopedDistillSample {
        anchor_top_k: 0,
        ..sample.clone()
    };
    assert!(trainer
        .train_step(&mut model, &bad_zero_k, None, None, None)
        .is_err());

    let bad_big_k = LoopedDistillSample {
        anchor_top_k: base.vocab_size + 1,
        ..sample
    };
    assert!(trainer
        .train_step(&mut model, &bad_big_k, None, None, None)
        .is_err());
}
