//! Domain tagging, assistant-response sanity filtering, and isolated `rustc`
//! verification for Rust code blocks extracted from conversations.

use crate::continual::schema::{ConversationRecord, DomainTag, VerificationStatus};
use crate::tokenizer::ChatRole;
use std::io::Read;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

static VERIFY_NONCE: AtomicU64 = AtomicU64::new(0);

struct TempDirGuard(PathBuf);

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn contains_word_term(haystack: &str, term: &str) -> bool {
    if term.contains(' ')
        || term.contains('-')
        || term.contains('/')
        || term.contains('<')
        || term.contains('#')
        || term.contains('`')
        || term.contains('\'')
    {
        return haystack.contains(term);
    }
    let bytes = haystack.as_bytes();
    let t_len = term.len();
    let mut start = 0;
    while let Some(rel) = haystack[start..].find(term) {
        let pos = start + rel;
        let end = pos + t_len;
        let left_ok = pos == 0 || !bytes[pos - 1].is_ascii_alphanumeric();
        let right_ok = end == bytes.len() || !bytes[end].is_ascii_alphanumeric();
        if left_ok && right_ok {
            return true;
        }
        start = pos + 1;
    }
    false
}

/// Assign domain tags (`Ultrasound`, `Physics`, `Biology`, `Rust`, `General`)
/// using high-precision domain keyword and unit heuristics.
#[must_use]
pub fn tag_domains(text: &str) -> Vec<DomainTag> {
    let lower = text.to_ascii_lowercase();
    let mut tags = Vec::new();

    let ultrasound_terms = [
        "ultrasound",
        "acoustic",
        "transducer",
        "beamform",
        "cavitation",
        "westervelt",
        "kzk",
        "hifu",
        "mhz",
        "b/a",
        "attenuation",
        "acoustic impedance",
        "kwavers",
        "doppler",
        "photoacoustic",
        "sonoluminescence",
        "bubble",
    ];
    let physics_terms = [
        "wave equation",
        "navier-stokes",
        "maxwell",
        "pde",
        "helmholtz",
        "green's function",
        "pennes",
        "bioheat",
        "fourier",
        "hamiltonian",
        "lagrangian",
        "eigenvalue",
        "aequitas",
        "si unit",
        "dimensional analysis",
        "pressure",
        "joule",
    ];
    let biology_terms = [
        "tissue",
        "cell",
        "thermal dose",
        "cem43",
        "apoptosis",
        "necrosis",
        "asclepius",
        "blood-brain barrier",
        "tumor",
        "oncology",
        "neuron",
        "protein",
        "membrane",
        "vascular",
        "perfusion",
        "radiotherapy",
    ];
    let rust_terms = [
        "fn ",
        "impl ",
        "trait ",
        "struct ",
        "enum ",
        "cargo ",
        "rustc",
        "borrow checker",
        "lifetime",
        "#[derive",
        "pub fn ",
        "result<",
        "option<",
        "```rust",
    ];

    if ultrasound_terms
        .iter()
        .any(|t| contains_word_term(&lower, t))
    {
        tags.push(DomainTag::Ultrasound);
    }
    if physics_terms.iter().any(|t| contains_word_term(&lower, t)) {
        tags.push(DomainTag::Physics);
    }
    if biology_terms.iter().any(|t| contains_word_term(&lower, t)) {
        tags.push(DomainTag::Biology);
    }
    if rust_terms.iter().any(|t| contains_word_term(&lower, t)) {
        tags.push(DomainTag::Rust);
    }
    if tags.is_empty() {
        tags.push(DomainTag::General);
    }
    tags
}

/// Extract fenced ```` ```rust ... ``` ```` (including `rust,no_run` / `rust,ignore`
/// and 4-backtick fences) code blocks from Markdown text.
#[must_use]
pub fn extract_rust_blocks(text: &str) -> Vec<String> {
    let mut blocks = Vec::new();
    let mut fence_len = 0usize;
    let mut buf = String::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if fence_len == 0 {
            let ticks = trimmed.bytes().take_while(|&b| b == b'`').count();
            if ticks >= 3 {
                let info = trimmed[ticks..].trim();
                let lang = info
                    .split(|c: char| c == ',' || c.is_whitespace())
                    .next()
                    .unwrap_or("");
                if lang.eq_ignore_ascii_case("rust") || lang.eq_ignore_ascii_case("rs") {
                    fence_len = ticks;
                    buf.clear();
                }
            }
        } else {
            let ticks = trimmed.bytes().take_while(|&b| b == b'`').count();
            if ticks >= fence_len && trimmed[ticks..].trim().is_empty() {
                let code = buf.trim();
                if !code.is_empty() {
                    blocks.push(code.to_owned());
                }
                fence_len = 0;
                buf.clear();
            } else {
                buf.push_str(line);
                buf.push('\n');
            }
        }
    }
    blocks
}

fn is_rust_whitespace(c: char) -> bool {
    c.is_whitespace()
        || matches!(
            c,
            '\u{0085}' | '\u{200E}' | '\u{200F}' | '\u{2028}' | '\u{2029}'
        )
}

fn is_ident_start(c: char) -> bool {
    c == '_' || c.is_alphabetic()
}

fn is_ident_continue(c: char) -> bool {
    c == '_' || c.is_alphanumeric()
}

fn contains_forbidden_macro(code: &str) -> Option<&'static str> {
    #[derive(Clone, Debug, PartialEq, Eq)]
    enum Tok {
        Ident(String),
        Bang,
        Hash,
        LBracket,
        RBracket,
        Other,
    }

    let chars: Vec<char> = code.chars().collect();
    let n = chars.len();
    let mut i = 0usize;
    let mut tokens: Vec<Tok> = Vec::new();

    while i < n {
        let c = chars[i];
        if is_rust_whitespace(c) {
            i += 1;
            continue;
        }
        // Line comment `//...`
        if c == '/' && chars.get(i + 1) == Some(&'/') {
            i += 2;
            while i < n && chars[i] != '\n' {
                i += 1;
            }
            continue;
        }
        // Nested block comment `/* ... */`
        if c == '/' && chars.get(i + 1) == Some(&'*') {
            i += 2;
            let mut depth = 1usize;
            while i < n && depth > 0 {
                if chars[i] == '/' && chars.get(i + 1) == Some(&'*') {
                    depth += 1;
                    i += 2;
                } else if chars[i] == '*' && chars.get(i + 1) == Some(&'/') {
                    depth -= 1;
                    i += 2;
                } else {
                    i += 1;
                }
            }
            continue;
        }
        // Raw string / byte-string / C-string literal: `r#"..."#`, `br#"..."#`, `cr#"..."#`
        let raw_prefix_len = if c == 'r' {
            Some(1usize)
        } else if matches!(c, 'b' | 'c') && chars.get(i + 1) == Some(&'r') {
            Some(2usize)
        } else {
            None
        };
        if let Some(prefix_len) = raw_prefix_len {
            let next = i + prefix_len;
            if (chars.get(next) == Some(&'"') || chars.get(next) == Some(&'#'))
                && !matches!(
                    (chars.get(next), chars.get(next + 1)),
                    (Some(&'#'), Some(&c2)) if is_ident_start(c2)
                )
            {
                let mut j = next;
                let mut hashes = 0usize;
                while j < n && chars[j] == '#' {
                    hashes += 1;
                    j += 1;
                }
                if chars.get(j) == Some(&'"') {
                    j += 1;
                    while j < n {
                        if chars[j] == '"' {
                            let mut h = 0usize;
                            while h < hashes && chars.get(j + 1 + h) == Some(&'#') {
                                h += 1;
                            }
                            if h == hashes {
                                j += 1 + hashes;
                                break;
                            }
                        }
                        j += 1;
                    }
                    i = j;
                    tokens.push(Tok::Other);
                    continue;
                }
            }
        }
        // Standard string literal `"..."`
        if c == '"' {
            i += 1;
            while i < n {
                if chars[i] == '\\' {
                    i += 2;
                } else if chars[i] == '"' {
                    i += 1;
                    break;
                } else {
                    i += 1;
                }
            }
            tokens.push(Tok::Other);
            continue;
        }
        // Char literal `'a'` (avoid skipping lifetimes like `'a`)
        if c == '\'' {
            if chars.get(i + 1) == Some(&'\\') {
                i += 2;
                while i < n && chars[i] != '\'' {
                    if chars[i] == '\\' {
                        i += 2;
                    } else {
                        i += 1;
                    }
                }
                if i < n {
                    i += 1;
                }
                tokens.push(Tok::Other);
                continue;
            }
            if chars.get(i + 2) == Some(&'\'') {
                i += 3;
                tokens.push(Tok::Other);
                continue;
            }
            i += 1;
            tokens.push(Tok::Other);
            continue;
        }
        // Raw identifier `r#ident`
        if c == 'r'
            && chars.get(i + 1) == Some(&'#')
            && chars.get(i + 2).is_some_and(|&ch| is_ident_start(ch))
        {
            i += 2;
            let start = i;
            while i < n && is_ident_continue(chars[i]) {
                i += 1;
            }
            let ident: String = chars[start..i].iter().collect();
            tokens.push(Tok::Ident(ident));
            continue;
        }
        if is_ident_start(c) {
            let start = i;
            i += 1;
            while i < n && is_ident_continue(chars[i]) {
                i += 1;
            }
            let ident: String = chars[start..i].iter().collect();
            tokens.push(Tok::Ident(ident));
            continue;
        }
        match c {
            '!' => tokens.push(Tok::Bang),
            '#' => tokens.push(Tok::Hash),
            '[' => tokens.push(Tok::LBracket),
            ']' => tokens.push(Tok::RBracket),
            _ => tokens.push(Tok::Other),
        }
        i += 1;
    }

    let mut idx = 0usize;
    while idx < tokens.len() {
        if let Tok::Ident(ref name) = tokens[idx] {
            if tokens.get(idx + 1) == Some(&Tok::Bang) {
                match name.as_str() {
                    "include_str" => return Some("include_str!"),
                    "include_bytes" => return Some("include_bytes!"),
                    "include" => return Some("include!"),
                    "option_env" => return Some("option_env!"),
                    "env" => return Some("env!"),
                    "macro_rules" => return Some("macro_rules!"),
                    _ => {}
                }
            }
        }
        if tokens[idx] == Tok::Hash {
            let start = if tokens.get(idx + 1) == Some(&Tok::Bang)
                && tokens.get(idx + 2) == Some(&Tok::LBracket)
            {
                Some(idx + 3)
            } else if tokens.get(idx + 1) == Some(&Tok::LBracket) {
                Some(idx + 2)
            } else {
                None
            };
            if let Some(mut j) = start {
                let mut depth = 1usize;
                while j < tokens.len() && depth > 0 {
                    match &tokens[j] {
                        Tok::LBracket => depth += 1,
                        Tok::RBracket => depth -= 1,
                        Tok::Ident(name) if name == "path" => return Some("#[path"),
                        Tok::Ident(name) if name == "cfg_attr" => return Some("#[cfg_attr"),
                        _ => {}
                    }
                    j += 1;
                }
            }
        }
        idx += 1;
    }
    None
}

/// Verify a standalone Rust snippet by type/borrow-checking it with
/// `rustc --crate-type lib --edition 2021 --emit=metadata` in a unique,
/// RAII-cleaned temporary directory with a hard wall-clock timeout and a
/// pre-screen rejecting host-file/env compile-time macros.
pub fn verify_rust_snippet(code: &str, label: &str) -> Result<String, String> {
    if let Some(pat) = contains_forbidden_macro(code) {
        return Err(format!(
            "rustc_blocked:{label}: forbidden macro/attribute '{pat}'"
        ));
    }
    let nonce = VERIFY_NONCE.fetch_add(1, Ordering::Relaxed);
    let safe_label: String = label
        .chars()
        .take(32)
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect();
    let tmp_dir = std::env::temp_dir().join(format!(
        "coeus_llm_rustc_verify_{}_{}_{}",
        std::process::id(),
        nonce,
        safe_label
    ));
    std::fs::create_dir_all(&tmp_dir).map_err(|e| format!("temp dir error: {e}"))?;
    let tmp_dir = std::fs::canonicalize(&tmp_dir).unwrap_or(tmp_dir);
    let _cleanup = TempDirGuard(tmp_dir.clone());
    let src_path = tmp_dir.join("snippet.rs");
    let out_path = tmp_dir.join("libsnippet.rmeta");

    std::fs::write(&src_path, code).map_err(|e| format!("snippet write error: {e}"))?;

    let mut cmd = Command::new("rustc");
    cmd.current_dir(&tmp_dir);
    cmd.env_clear();
    for var in ["PATH", "HOME", "TMPDIR", "RUSTUP_HOME", "CARGO_HOME"] {
        if let Some(val) = std::env::var_os(var) {
            cmd.env(var, val);
        }
    }
    let mut child = cmd
        .arg("--crate-type")
        .arg("lib")
        .arg("--edition")
        .arg("2021")
        .arg("--emit=metadata")
        .arg("--allow")
        .arg("dead_code")
        .arg("--allow")
        .arg("unused_variables")
        .arg(&src_path)
        .arg("-o")
        .arg(&out_path)
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("rustc_exec_error:{e}"))?;

    // Drain stderr concurrently so large rustc diagnostics (>64 KiB OS pipe
    // buffer) cannot deadlock and trigger a false wall-clock timeout.
    let stderr_handle = child.stderr.take().map(|mut stderr| {
        std::thread::spawn(move || {
            const MAX_CAPTURE: usize = 64 * 1024;
            let mut captured = Vec::new();
            let mut buf = [0u8; 4096];
            loop {
                match stderr.read(&mut buf) {
                    Ok(0) => break,
                    Ok(n) => {
                        if captured.len() < MAX_CAPTURE {
                            let take = n.min(MAX_CAPTURE - captured.len());
                            captured.extend_from_slice(&buf[..take]);
                        }
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                    Err(_) => break,
                }
            }
            captured
        })
    });

    let timeout = Duration::from_secs(10);
    let start = Instant::now();
    let status = loop {
        match child.try_wait() {
            Ok(Some(st)) => break st,
            Ok(None) => {
                if start.elapsed() >= timeout {
                    let _ = child.kill();
                    let _ = child.wait();
                    if let Some(handle) = stderr_handle {
                        let _ = handle.join();
                    }
                    return Err(format!("rustc_timeout:{label}: exceeded 10s"));
                }
                std::thread::sleep(Duration::from_millis(20));
            }
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                if let Some(handle) = stderr_handle {
                    let _ = handle.join();
                }
                return Err(format!("rustc_wait_error:{e}"));
            }
        }
    };

    let stderr_buf = stderr_handle
        .and_then(|h| h.join().ok())
        .unwrap_or_default();
    if status.success() {
        return Ok(format!("rustc_ok:{label}"));
    }
    let stderr = String::from_utf8_lossy(&stderr_buf);
    let first_line = stderr.lines().next().unwrap_or("compile error");
    Err(format!("rustc_fail:{label}: {first_line}"))
}

fn contains_unsafe_exec_token(code: &str) -> Option<&'static str> {
    // Reject obvious host-interaction or unsafe constructs before executing
    // model-generated Rust code against a behavioral test harness.
    [
        "unsafe",
        "std::process",
        "std::fs",
        "std::net",
        "std::env",
        "std::ffi",
        "extern ",
    ]
    .into_iter()
    .find(|&pat| code.contains(pat))
}

/// Compile and execute a standalone Rust snippet against `test_harness`
/// (`fn main() { ... }`) in an isolated, RAII-cleaned temporary directory with
/// environment clearing and hard wall-clock timeouts.
///
/// # Errors
///
/// Returns an error string if the snippet contains forbidden macros/unsafe host
/// APIs, fails to compile, times out, or fails the runtime assertions in
/// `test_harness`.
pub fn verify_rust_snippet_with_harness(
    code: &str,
    test_harness: &str,
    label: &str,
) -> Result<String, String> {
    if let Some(pat) = contains_forbidden_macro(code) {
        return Err(format!(
            "rustc_blocked:{label}: forbidden macro/attribute '{pat}'"
        ));
    }
    if let Some(pat) = contains_unsafe_exec_token(code) {
        return Err(format!(
            "rustc_blocked:{label}: disallowed token '{pat}' in executable harness check"
        ));
    }
    let nonce = VERIFY_NONCE.fetch_add(1, Ordering::Relaxed);
    let safe_label: String = label
        .chars()
        .take(32)
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect();
    let tmp_dir = std::env::temp_dir().join(format!(
        "coeus_llm_rustc_exec_{}_{}_{}",
        std::process::id(),
        nonce,
        safe_label
    ));
    std::fs::create_dir_all(&tmp_dir).map_err(|e| format!("temp dir error: {e}"))?;
    let tmp_dir = std::fs::canonicalize(&tmp_dir).unwrap_or(tmp_dir);
    let _cleanup = TempDirGuard(tmp_dir.clone());
    let src_path = tmp_dir.join("harness.rs");
    let bin_path = tmp_dir.join("harness_bin");

    let combined = format!("{code}\n\n{test_harness}\n");
    std::fs::write(&src_path, combined).map_err(|e| format!("harness write error: {e}"))?;

    let mut cmd = Command::new("rustc");
    cmd.current_dir(&tmp_dir);
    cmd.env_clear();
    for var in ["PATH", "HOME", "TMPDIR", "RUSTUP_HOME", "CARGO_HOME"] {
        if let Some(val) = std::env::var_os(var) {
            cmd.env(var, val);
        }
    }
    let mut child = cmd
        .arg("--edition")
        .arg("2021")
        .arg("--allow")
        .arg("dead_code")
        .arg("--allow")
        .arg("unused_variables")
        .arg(&src_path)
        .arg("-o")
        .arg(&bin_path)
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("rustc_exec_error:{e}"))?;

    let stderr_handle = child.stderr.take().map(|mut stderr| {
        std::thread::spawn(move || {
            const MAX_CAPTURE: usize = 64 * 1024;
            let mut captured = Vec::new();
            let mut buf = [0u8; 4096];
            loop {
                match stderr.read(&mut buf) {
                    Ok(0) => break,
                    Ok(n) => {
                        if captured.len() < MAX_CAPTURE {
                            let take = n.min(MAX_CAPTURE - captured.len());
                            captured.extend_from_slice(&buf[..take]);
                        }
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                    Err(_) => break,
                }
            }
            captured
        })
    });

    let compile_timeout = Duration::from_secs(10);
    let start = Instant::now();
    let status = loop {
        match child.try_wait() {
            Ok(Some(st)) => break st,
            Ok(None) => {
                if start.elapsed() >= compile_timeout {
                    let _ = child.kill();
                    let _ = child.wait();
                    if let Some(handle) = stderr_handle {
                        let _ = handle.join();
                    }
                    return Err(format!("rustc_timeout:{label}: compile exceeded 10s"));
                }
                std::thread::sleep(Duration::from_millis(20));
            }
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                if let Some(handle) = stderr_handle {
                    let _ = handle.join();
                }
                return Err(format!("rustc_wait_error:{e}"));
            }
        }
    };
    let stderr_buf = stderr_handle
        .and_then(|h| h.join().ok())
        .unwrap_or_default();
    if !status.success() {
        let stderr = String::from_utf8_lossy(&stderr_buf);
        let first_line = stderr.lines().next().unwrap_or("compile error");
        return Err(format!("rustc_harness_compile_fail:{label}: {first_line}"));
    }

    let mut run_cmd = Command::new(&bin_path);
    run_cmd.current_dir(&tmp_dir);
    run_cmd.env_clear();
    let mut run_child = run_cmd
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("rustc_harness_spawn_error:{e}"))?;
    let run_stderr = run_child.stderr.take().map(|mut stderr| {
        std::thread::spawn(move || {
            const MAX_CAPTURE: usize = 16 * 1024;
            let mut captured = Vec::new();
            let mut buf = [0u8; 4096];
            loop {
                match stderr.read(&mut buf) {
                    Ok(0) => break,
                    Ok(n) => {
                        if captured.len() < MAX_CAPTURE {
                            let take = n.min(MAX_CAPTURE - captured.len());
                            captured.extend_from_slice(&buf[..take]);
                        }
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                    Err(_) => break,
                }
            }
            captured
        })
    });
    let run_timeout = Duration::from_secs(15);
    let run_start = Instant::now();
    let run_status = loop {
        match run_child.try_wait() {
            Ok(Some(st)) => break st,
            Ok(None) => {
                if run_start.elapsed() >= run_timeout {
                    let _ = run_child.kill();
                    let _ = run_child.wait();
                    if let Some(handle) = run_stderr {
                        let _ = handle.join();
                    }
                    return Err(format!(
                        "rustc_harness_timeout:{label}: runtime exceeded 15s"
                    ));
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            Err(e) => {
                let _ = run_child.kill();
                let _ = run_child.wait();
                if let Some(handle) = run_stderr {
                    let _ = handle.join();
                }
                return Err(format!("rustc_harness_wait_error:{e}"));
            }
        }
    };
    let run_err_buf = run_stderr.and_then(|h| h.join().ok()).unwrap_or_default();
    if run_status.success() {
        return Ok(format!("rustc_exec_ok:{label}"));
    }
    let err_txt = String::from_utf8_lossy(&run_err_buf);
    let first_line = err_txt.lines().next().unwrap_or("runtime assertion failed");
    Err(format!("rustc_harness_fail:{label}: {first_line}"))
}

fn is_refusal_only(text: &str) -> bool {
    let lower = text.trim().to_ascii_lowercase();
    if lower.len() > 260 {
        return false;
    }
    let patterns = [
        "i cannot fulfill this request",
        "i'm sorry, i can't",
        "i am unable to assist with that",
        "as an ai language model, i cannot",
    ];
    patterns.iter().any(|p| lower.contains(p))
}

/// Tag domains, run sanity filters, and verify any standalone Rust code blocks
/// in assistant turns of `record`.
pub fn verify_conversation_record(record: &mut ConversationRecord, check_rustc: bool) {
    let combined: String = record
        .turns
        .iter()
        .map(|t| t.content.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    if record.domain_tags.is_empty() {
        record.domain_tags = tag_domains(&combined);
    }

    let assistant_turns: Vec<&str> = record
        .turns
        .iter()
        .filter(|t| t.role == ChatRole::Assistant)
        .map(|t| t.content.as_str())
        .collect();
    if assistant_turns.is_empty() {
        record.verification = VerificationStatus::Failed {
            reason: "no assistant turns present".to_owned(),
        };
        record.quality_score = 0.0;
        return;
    }
    if assistant_turns.iter().all(|t| is_refusal_only(t)) {
        record.verification = VerificationStatus::Failed {
            reason: "refusal-only assistant response".to_owned(),
        };
        record.quality_score = 0.0;
        return;
    }

    let mut receipts = Vec::new();
    let mut rust_failures = Vec::new();
    if check_rustc {
        let mut block_idx = 0usize;
        for turn_text in assistant_turns {
            for block in extract_rust_blocks(turn_text) {
                match verify_rust_snippet(
                    &block,
                    &format!("{}_{block_idx}", record.conversation_id),
                ) {
                    Ok(receipt) => receipts.push(receipt),
                    Err(err) => rust_failures.push(err),
                }
                block_idx += 1;
            }
        }
    }

    if !rust_failures.is_empty() {
        record.verification = VerificationStatus::Failed {
            reason: rust_failures.join("; "),
        };
        record.quality_score *= 0.2;
    } else if !receipts.is_empty() {
        record.verification = VerificationStatus::Passed { receipts };
        record.quality_score = (record.quality_score * 1.35).min(2.0);
    } else {
        record.verification = VerificationStatus::Passed {
            receipts: vec!["sanity_ok".to_owned()],
        };
    }
}
