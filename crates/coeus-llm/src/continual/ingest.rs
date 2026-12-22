//! Multi-model conversation importers, Atlas domain corpus miner, SimHash
//! near-duplicate filter, and secret/PII scrubber.

use crate::continual::schema::{ConversationRecord, DomainTag, VerificationStatus};
use crate::tokenizer::{ChatRole, ChatTurn};
use std::collections::{HashMap, HashSet};
use std::path::Path;

/// Redact common API keys, bearer tokens, private key blocks, user home paths,
/// and email addresses while preserving surrounding punctuation/delimiters.
#[must_use]
pub fn scrub_secrets_and_pii(text: &str) -> String {
    let mut out = text.to_owned();

    // Redact PEM private key blocks (including unclosed blocks truncated at EOF).
    while let Some(start) = out.find("-----BEGIN ") {
        if let Some(rel_end) = out[start..].find("-----END ") {
            let end_line_start = start + rel_end;
            let end = out[end_line_start..]
                .find('\n')
                .map_or(out.len(), |i| end_line_start + i);
            out.replace_range(start..end, "[REDACTED_PRIVATE_KEY]");
        } else {
            out.replace_range(start..out.len(), "[REDACTED_PRIVATE_KEY]");
            break;
        }
    }

    // Delimiter-preserving token-level redaction.
    let is_delim = |c: char| {
        c.is_ascii_whitespace()
            || matches!(
                c,
                '"' | '\''
                    | ','
                    | ';'
                    | ')'
                    | '('
                    | '`'
                    | '<'
                    | '>'
                    | '['
                    | ']'
                    | '{'
                    | '}'
                    | '='
                    | ':'
            )
    };
    let mut result = String::with_capacity(out.len());
    let mut idx = 0;
    while idx < out.len() {
        let ch = out[idx..].chars().next().unwrap_or(' ');
        if is_delim(ch) {
            result.push(ch);
            idx += ch.len_utf8();
            continue;
        }
        let start = idx;
        while idx < out.len() {
            let c = out[idx..].chars().next().unwrap_or(' ');
            if is_delim(c) {
                break;
            }
            idx += c.len_utf8();
        }
        let token = &out[start..idx];
        let trimmed = token.trim_end_matches('.');
        let trailing_dots = &token[trimmed.len()..];
        if is_secret_token(trimmed) {
            result.push_str("[REDACTED_SECRET]");
            result.push_str(trailing_dots);
        } else if is_email_token(trimmed) {
            result.push_str("[REDACTED_EMAIL]");
            result.push_str(trailing_dots);
        } else if let Some(redacted) = scrub_user_home_path(token) {
            result.push_str(&redacted);
        } else {
            result.push_str(token);
        }
    }
    result
}

fn scrub_user_home_path(tok: &str) -> Option<String> {
    for prefix in ["/Users/", "/home/"] {
        if let Some(rest) = tok.strip_prefix(prefix) {
            let user_end = rest.find('/').unwrap_or(rest.len());
            if user_end > 0 {
                return Some(format!("{prefix}[REDACTED_USER]{}", &rest[user_end..]));
            }
        }
    }
    None
}

fn is_secret_token(tok: &str) -> bool {
    let prefixes = [
        "sk-",
        "sk_live_",
        "sk_test_",
        "pk_live_",
        "ghp_",
        "gho_",
        "ghs_",
        "ghu_",
        "github_pat_",
        "glpat-",
        "AIza",
        "ya29.",
        "xoxb-",
        "xoxp-",
        "AKIA",
        "ASIA",
        "hf_",
        "SG.",
        "npm_",
        "pypi-",
    ];
    if prefixes.iter().any(|p| tok.starts_with(p)) && tok.len() >= 16 {
        return true;
    }
    if tok.starts_with("eyJ") && tok.matches('.').count() == 2 && tok.len() > 30 {
        return true;
    }
    false
}

fn is_email_token(tok: &str) -> bool {
    let Some((local, domain)) = tok.split_once('@') else {
        return false;
    };
    let Some(tld) = domain.rsplit('.').next() else {
        return false;
    };
    // Require an alphabetic TLD (>= 2 chars) so crate versions like `serde@1.0.210` are not scrubbed.
    !local.is_empty()
        && !domain.is_empty()
        && domain.contains('.')
        && !domain.contains('@')
        && tld.len() >= 2
        && tld.bytes().all(|b| b.is_ascii_alphabetic())
        && local
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-' | b'+'))
        && domain
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-'))
}

/// Scrub all turns inside a [`ConversationRecord`] in place.
pub fn scrub_record(record: &mut ConversationRecord) {
    for turn in &mut record.turns {
        turn.content = scrub_secrets_and_pii(&turn.content);
        if let Some(ref mut r) = turn.reasoning {
            *r = scrub_secrets_and_pii(r);
        }
    }
}

/// Compute a 64-bit SimHash fingerprint over lowercase whitespace-delimited words.
#[must_use]
pub fn simhash64(text: &str) -> u64 {
    let mut accum = [0i32; 64];
    for word in text.split_whitespace() {
        // FNV-1a 64-bit hash (deterministic across runs and Rust versions).
        let mut h = 0xcbf2_9ce4_8422_2325_u64;
        for b in word.bytes().map(|c| c.to_ascii_lowercase()) {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
        for (bit, slot) in accum.iter_mut().enumerate() {
            if (h >> bit) & 1 == 1 {
                *slot += 1;
            } else {
                *slot -= 1;
            }
        }
    }
    let mut out = 0u64;
    for (bit, &val) in accum.iter().enumerate() {
        if val > 0 {
            out |= 1u64 << bit;
        }
    }
    out
}

/// Near-duplicate filter using Hamming distance on 64-bit SimHash fingerprints.
#[derive(Debug, Clone)]
pub struct SimHashDeduplicator {
    max_hamming_distance: u32,
    seen: Vec<u64>,
}

impl SimHashDeduplicator {
    /// Create a deduplicator rejecting texts within `max_hamming_distance` bits.
    #[must_use]
    pub fn new(max_hamming_distance: u32) -> Self {
        Self {
            max_hamming_distance,
            seen: Vec::new(),
        }
    }

    /// Return `true` and record the fingerprint if `text` is novel; `false` if duplicate.
    pub fn insert_if_novel(&mut self, text: &str) -> bool {
        let fp = simhash64(text);
        if self
            .seen
            .iter()
            .any(|&prev| (prev ^ fp).count_ones() <= self.max_hamming_distance)
        {
            return false;
        }
        self.seen.push(fp);
        true
    }
}

/// Default cap on transcript files read when walking a directory.
const DEFAULT_MAX_TRANSCRIPT_FILES: usize = 200;
/// Maximum bytes read from a single transcript JSONL file (4 MiB).
const MAX_TRANSCRIPT_FILE_BYTES: u64 = 4 * 1024 * 1024;

/// Collect byte offsets of lines that are outside fenced code blocks (` ``` ` / `~~~`).
/// Returns `(fence_state_at_line_start)` per line byte range.
fn find_tag_outside_fences(text: &str, tag: &str, find_last: bool) -> Option<usize> {
    let mut in_fence: Option<char> = None;
    let mut found: Option<usize> = None;
    let mut line_start = 0usize;

    for raw_line in text.split_inclusive('\n') {
        let trimmed = raw_line.trim_start();
        let is_fence_line = if let Some(fc) = in_fence {
            trimmed.len() >= 3 && trimmed.bytes().take(3).all(|b| b == fc as u8)
        } else {
            trimmed.starts_with("```") || trimmed.starts_with("~~~")
        };
        if is_fence_line {
            if in_fence.is_some() {
                in_fence = None;
            } else {
                in_fence = trimmed.chars().next();
            }
            line_start += raw_line.len();
            continue;
        }
        if in_fence.is_none() {
            let mut search_from = 0usize;
            while let Some(rel) = raw_line[search_from..].find(tag) {
                let abs = line_start + search_from + rel;
                if !find_last {
                    return Some(abs);
                }
                found = Some(abs);
                search_from += rel + tag.len();
            }
        }
        line_start += raw_line.len();
    }
    found
}

fn strip_metadata_blocks_outside_fences(text: &str) -> String {
    const OPEN: &str = "<ADDITIONAL_METADATA>";
    const CLOSE: &str = "</ADDITIONAL_METADATA>";

    let mut out = String::with_capacity(text.len());
    let mut in_fence: Option<char> = None;
    let mut in_metadata = false;
    let mut pending_meta = String::new();

    for raw_line in text.split_inclusive('\n') {
        if !in_metadata {
            let trimmed = raw_line.trim_start();
            let is_fence = if let Some(fc) = in_fence {
                trimmed.len() >= 3 && trimmed.bytes().take(3).all(|b| b == fc as u8)
            } else {
                trimmed.starts_with("```") || trimmed.starts_with("~~~")
            };
            if is_fence {
                in_fence = if in_fence.is_some() {
                    None
                } else {
                    trimmed.chars().next()
                };
                out.push_str(raw_line);
                continue;
            }
            if in_fence.is_some() {
                out.push_str(raw_line);
                continue;
            }
        }

        let mut rest = raw_line;
        while !rest.is_empty() {
            if in_metadata {
                if let Some(close_idx) = rest.find(CLOSE) {
                    in_metadata = false;
                    pending_meta.clear();
                    rest = &rest[close_idx + CLOSE.len()..];
                } else {
                    pending_meta.push_str(rest);
                    break;
                }
            } else if let Some(open_idx) = rest.find(OPEN) {
                out.push_str(&rest[..open_idx]);
                pending_meta.push_str(OPEN);
                in_metadata = true;
                rest = &rest[open_idx + OPEN.len()..];
            } else {
                out.push_str(rest);
                break;
            }
        }
    }

    // If an `<ADDITIONAL_METADATA>` tag was never closed, preserve the text rather than truncating.
    if in_metadata {
        out.push_str(&pending_meta);
    }
    out
}

fn strip_antigravity_wrappers(raw: &str) -> String {
    let trimmed = raw.trim();
    let unwrapped = if let Some(after_open) = trimmed.strip_prefix("<USER_REQUEST>") {
        if let Some(close_idx) = find_tag_outside_fences(after_open, "</USER_REQUEST>", true) {
            after_open[..close_idx].trim()
        } else {
            trimmed
        }
    } else {
        trimmed
    };
    strip_metadata_blocks_outside_fences(unwrapped)
        .trim()
        .to_owned()
}

fn json_value_to_text(val: &serde_json::Value) -> String {
    match val {
        serde_json::Value::String(s) => s.trim().to_owned(),
        serde_json::Value::Array(parts) => parts
            .iter()
            .filter_map(|p| {
                let s = if let Some(s) = p.as_str() {
                    Some(s)
                } else {
                    p.get("text").and_then(serde_json::Value::as_str)
                }?;
                let t = s.trim();
                if t.is_empty() {
                    None
                } else {
                    Some(t)
                }
            })
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    }
}

fn extract_json_text_content(val: &serde_json::Value) -> String {
    if let Some(content) = val.get("content") {
        let s = json_value_to_text(content);
        if !s.is_empty() {
            return s;
        }
    }
    if let Some(text) = val.get("text") {
        return json_value_to_text(text);
    }
    String::new()
}

fn extract_json_reasoning(val: &serde_json::Value) -> Option<String> {
    if let Some(s) = val
        .get("reasoning")
        .or_else(|| val.get("thinking"))
        .and_then(serde_json::Value::as_str)
    {
        let t = s.trim();
        if !t.is_empty() {
            return Some(t.to_owned());
        }
    }
    if let Some(thoughts) = val.get("thoughts").and_then(serde_json::Value::as_array) {
        let mut parts = Vec::new();
        for item in thoughts {
            if let Some(s) = item.as_str() {
                let t = s.trim();
                if !t.is_empty() {
                    parts.push(t.to_owned());
                }
            } else if let Some(obj) = item.as_object() {
                let subject = obj
                    .get("subject")
                    .and_then(serde_json::Value::as_str)
                    .map(str::trim)
                    .unwrap_or("");
                let desc = obj
                    .get("description")
                    .or_else(|| obj.get("text"))
                    .and_then(serde_json::Value::as_str)
                    .map(str::trim)
                    .unwrap_or("");
                if !subject.is_empty() && !desc.is_empty() {
                    parts.push(format!("{subject}: {desc}"));
                } else if !desc.is_empty() {
                    parts.push(desc.to_owned());
                } else if !subject.is_empty() {
                    parts.push(subject.to_owned());
                }
            }
        }
        if !parts.is_empty() {
            return Some(parts.join("\n\n"));
        }
    }
    None
}

fn conversation_id_from_transcript_path(path: &Path, root: Option<&Path>) -> String {
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("antigravity_conv");
    if stem == "transcript" {
        if let Some(logs_dir) = path.parent() {
            if logs_dir.file_name().and_then(|s| s.to_str()) == Some("logs") {
                if let Some(sys_dir) = logs_dir.parent() {
                    if sys_dir.file_name().and_then(|s| s.to_str()) == Some(".system_generated") {
                        if let Some(conv_dir) = sys_dir.parent() {
                            if let Some(name) = conv_dir.file_name().and_then(|s| s.to_str()) {
                                if !name.is_empty() {
                                    return name.to_owned();
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    if let Some(base) = root {
        if let Ok(rel) = path.strip_prefix(base) {
            let mut segs: Vec<&str> = rel
                .parent()
                .into_iter()
                .flat_map(Path::components)
                .filter_map(|c| c.as_os_str().to_str())
                .filter(|s| !s.is_empty())
                .collect();
            segs.push(stem);
            if !segs.is_empty() {
                return segs.join("/");
            }
        }
    }
    if stem == "transcript" {
        if let Some(parent_name) = path
            .parent()
            .and_then(Path::file_name)
            .and_then(|s| s.to_str())
        {
            if !parent_name.is_empty() {
                return parent_name.to_owned();
            }
        }
    }
    stem.to_owned()
}

fn import_single_antigravity_file(
    path: &Path,
    root: Option<&Path>,
) -> std::io::Result<Option<ConversationRecord>> {
    use std::io::Read;

    let meta = std::fs::symlink_metadata(path)?;
    if !meta.file_type().is_file() || meta.len() > MAX_TRANSCRIPT_FILE_BYTES {
        return Ok(None);
    }
    let file = std::fs::File::open(path)?;
    let mut text = String::new();
    let bytes_read = file
        .take(MAX_TRANSCRIPT_FILE_BYTES.saturating_add(1))
        .read_to_string(&mut text)?;
    if (bytes_read as u64) > MAX_TRANSCRIPT_FILE_BYTES {
        return Ok(None);
    }

    let mut turns = Vec::new();
    let mut detected_model: Option<String> = None;
    let mut first_timestamp: Option<String> = None;

    for line in text.lines() {
        if line.trim().is_empty() {
            continue;
        }
        let Ok(val) = serde_json::from_str::<serde_json::Value>(line) else {
            continue;
        };
        // Skip Gemini CLI session metadata/patch lines.
        if val.get("kind").and_then(serde_json::Value::as_str) == Some("main")
            || val.get("$set").is_some()
        {
            continue;
        }
        let role_str = val
            .get("role")
            .or_else(|| val.get("type"))
            .and_then(serde_json::Value::as_str)
            .unwrap_or("");
        let (role, is_ag_user_input) = match role_str {
            "USER_INPUT" => (ChatRole::User, true),
            "PLANNER_RESPONSE" | "gemini" => (ChatRole::Assistant, false),
            "SYSTEM_MESSAGE" | "CHECKPOINT" | "GENERIC" => continue,
            other => match other.to_ascii_lowercase().as_str() {
                "user" | "human" => (ChatRole::User, false),
                "assistant" | "model" | "ai" => (ChatRole::Assistant, false),
                "system" => (ChatRole::System, false),
                _ => continue,
            },
        };
        let mut content = extract_json_text_content(&val);
        if is_ag_user_input {
            content = strip_antigravity_wrappers(&content);
        }
        if content.is_empty() {
            continue;
        }
        let reasoning = extract_json_reasoning(&val);
        if detected_model.is_none() {
            if let Some(m) = val.get("model").and_then(serde_json::Value::as_str) {
                let m_trim = m.trim();
                if !m_trim.is_empty() {
                    detected_model = Some(m_trim.to_owned());
                }
            }
        }
        if first_timestamp.is_none() {
            if let Some(ts) = val
                .get("created_at")
                .or_else(|| val.get("timestamp"))
                .and_then(serde_json::Value::as_str)
            {
                let ts_trim = ts.trim();
                if !ts_trim.is_empty() {
                    first_timestamp = Some(ts_trim.to_owned());
                }
            }
        }
        turns.push(ChatTurn {
            role,
            content,
            reasoning,
        });
    }
    if turns.is_empty() {
        return Ok(None);
    }
    let id = scrub_secrets_and_pii(&conversation_id_from_transcript_path(path, root));
    let source_model =
        scrub_secrets_and_pii(&detected_model.unwrap_or_else(|| "antigravity".to_owned()));
    let mut rec = ConversationRecord {
        conversation_id: id,
        source_model,
        timestamp: first_timestamp,
        domain_tags: Vec::new(),
        turns,
        quality_score: 1.0,
        verification: VerificationStatus::Unverified,
    };
    scrub_record(&mut rec);
    Ok(Some(rec))
}

fn collect_transcript_files(
    dir: &Path,
    out: &mut Vec<std::path::PathBuf>,
    max_files: usize,
    depth: usize,
    max_depth: usize,
) -> std::io::Result<()> {
    if out.len() >= max_files || depth > max_depth {
        return Ok(());
    }
    let dir_meta = if depth == 0 {
        std::fs::metadata(dir)
    } else {
        std::fs::symlink_metadata(dir)
    };
    let Ok(dir_meta) = dir_meta else {
        return Ok(());
    };
    if !dir_meta.file_type().is_dir() {
        return Ok(());
    }
    let mut entries: Vec<_> = std::fs::read_dir(dir)?.collect::<Result<_, _>>()?;
    entries.sort_by_key(std::fs::DirEntry::file_name);
    for entry in entries {
        if out.len() >= max_files {
            break;
        }
        let path = entry.path();
        let Ok(meta) = std::fs::symlink_metadata(&path) else {
            continue;
        };
        if meta.file_type().is_symlink() {
            continue;
        }
        if meta.file_type().is_dir() {
            collect_transcript_files(&path, out, max_files, depth + 1, max_depth)?;
        } else if meta.file_type().is_file() {
            let name = entry.file_name();
            let name_s = name.to_string_lossy();
            let is_match = name_s == "transcript.jsonl"
                || (name_s.starts_with("session-") && name_s.ends_with(".jsonl"));
            if is_match {
                out.push(path);
            }
        }
    }
    Ok(())
}

/// Import an Antigravity `transcript.jsonl`, Gemini CLI `session-*.jsonl`, or
/// legacy `{role, content}` JSONL log, or recursively discover up to `max_files`
/// matching logs inside a directory (without following symlinks).
///
/// Individual files exceeding 4 MiB are skipped to bound peak memory usage.
///
/// # Errors
///
/// Returns an I/O error if the transcript file or directory cannot be read.
pub fn import_antigravity_transcript_with_limit(
    path: &Path,
    max_files: usize,
) -> std::io::Result<Vec<ConversationRecord>> {
    let meta = std::fs::metadata(path)?;
    if meta.is_dir() {
        let mut files = Vec::new();
        collect_transcript_files(path, &mut files, max_files, 0, 16)?;
        let mut records = Vec::new();
        let mut seen_ids: HashSet<String> = HashSet::new();
        for file in files {
            if let Ok(Some(mut rec)) = import_single_antigravity_file(&file, Some(path)) {
                if !seen_ids.insert(rec.conversation_id.clone()) {
                    let base = rec.conversation_id.clone();
                    let mut suffix = 2usize;
                    loop {
                        let candidate = format!("{base}-{suffix}");
                        if seen_ids.insert(candidate.clone()) {
                            rec.conversation_id = candidate;
                            break;
                        }
                        suffix = suffix.saturating_add(1);
                    }
                }
                records.push(rec);
            }
        }
        return Ok(records);
    }
    Ok(import_single_antigravity_file(path, None)?
        .into_iter()
        .collect())
}

/// Import an Antigravity `transcript.jsonl`, Gemini CLI `session-*.jsonl`, or
/// legacy `{role, content}` JSONL log, or recursively discover up to 200
/// matching logs inside a directory (without following symlinks).
///
/// # Errors
///
/// Returns an I/O error if the transcript file or directory cannot be read.
pub fn import_antigravity_transcript(path: &Path) -> std::io::Result<Vec<ConversationRecord>> {
    import_antigravity_transcript_with_limit(path, DEFAULT_MAX_TRANSCRIPT_FILES)
}

/// Import a Markdown research log containing `## User` / `## Assistant` sections.
///
/// # Errors
///
/// Returns an I/O error if the file cannot be read.
pub fn import_markdown_log(path: &Path) -> std::io::Result<Vec<ConversationRecord>> {
    let text = std::fs::read_to_string(path)?;
    let mut turns = Vec::new();
    let mut current_role: Option<ChatRole> = None;
    let mut buf = String::new();

    let flush = |role: &mut Option<ChatRole>, buf: &mut String, out: &mut Vec<ChatTurn>| {
        if let Some(r) = role.take() {
            let trimmed = buf.trim();
            if !trimmed.is_empty() {
                out.push(ChatTurn {
                    role: r,
                    content: trimmed.to_owned(),
                    reasoning: None,
                });
            }
        }
        buf.clear();
    };

    let mut in_fence = false;
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("```") {
            in_fence = !in_fence;
            if current_role.is_some() {
                buf.push_str(line);
                buf.push('\n');
            }
            continue;
        }
        if !in_fence {
            let lower = trimmed.to_ascii_lowercase();
            if lower == "## user" || lower == "### user" {
                flush(&mut current_role, &mut buf, &mut turns);
                current_role = Some(ChatRole::User);
                continue;
            } else if lower == "## assistant" || lower == "### assistant" {
                flush(&mut current_role, &mut buf, &mut turns);
                current_role = Some(ChatRole::Assistant);
                continue;
            } else if lower == "## system" || lower == "### system" {
                flush(&mut current_role, &mut buf, &mut turns);
                current_role = Some(ChatRole::System);
                continue;
            }
        }
        if current_role.is_some() {
            buf.push_str(line);
            buf.push('\n');
        }
    }
    flush(&mut current_role, &mut buf, &mut turns);

    if turns.is_empty() {
        return Ok(Vec::new());
    }
    let id = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("markdown_log")
        .to_owned();
    let mut rec = ConversationRecord {
        conversation_id: id,
        source_model: "markdown_log".to_owned(),
        timestamp: None,
        domain_tags: Vec::new(),
        turns,
        quality_score: 1.0,
        verification: VerificationStatus::Unverified,
    };
    scrub_record(&mut rec);
    Ok(vec![rec])
}

/// Import a Claude `conversations.json` export.
///
/// # Errors
///
/// Returns an I/O or JSON parse error if the export cannot be read.
pub fn import_claude_export(path: &Path) -> std::io::Result<Vec<ConversationRecord>> {
    let text = std::fs::read_to_string(path)?;
    let arr: Vec<serde_json::Value> = serde_json::from_str(&text).map_err(std::io::Error::other)?;
    let mut records = Vec::new();
    for (idx, conv) in arr.into_iter().enumerate() {
        let id = conv
            .get("uuid")
            .and_then(serde_json::Value::as_str)
            .map_or_else(|| format!("claude_{idx}"), ToOwned::to_owned);
        let ts = conv
            .get("created_at")
            .and_then(serde_json::Value::as_str)
            .map(ToOwned::to_owned);
        let mut turns = Vec::new();
        if let Some(messages) = conv
            .get("chat_messages")
            .and_then(serde_json::Value::as_array)
        {
            for msg in messages {
                let role = match msg
                    .get("sender")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or("")
                {
                    "human" => ChatRole::User,
                    "assistant" => ChatRole::Assistant,
                    _ => continue,
                };
                let mut content_text = msg
                    .get("text")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or("")
                    .trim()
                    .to_owned();
                let mut reasoning: Option<String> = None;
                if content_text.is_empty() {
                    if let Some(parts) = msg.get("content").and_then(serde_json::Value::as_array) {
                        let mut text_parts = Vec::new();
                        let mut think_parts = Vec::new();
                        for part in parts {
                            match part.get("type").and_then(serde_json::Value::as_str) {
                                Some("thinking") => {
                                    if let Some(t) = part
                                        .get("thinking")
                                        .or_else(|| part.get("text"))
                                        .and_then(serde_json::Value::as_str)
                                    {
                                        think_parts.push(t);
                                    }
                                }
                                _ => {
                                    if let Some(t) =
                                        part.get("text").and_then(serde_json::Value::as_str)
                                    {
                                        text_parts.push(t);
                                    }
                                }
                            }
                        }
                        content_text = text_parts.join("\n").trim().to_owned();
                        if !think_parts.is_empty() {
                            reasoning = Some(think_parts.join("\n").trim().to_owned());
                        }
                    }
                }
                if !content_text.is_empty() {
                    turns.push(ChatTurn {
                        role,
                        content: content_text,
                        reasoning,
                    });
                }
            }
        }
        if !turns.is_empty() {
            let mut rec = ConversationRecord {
                conversation_id: id,
                source_model: "claude".to_owned(),
                timestamp: ts,
                domain_tags: Vec::new(),
                turns,
                quality_score: 1.0,
                verification: VerificationStatus::Unverified,
            };
            scrub_record(&mut rec);
            records.push(rec);
        }
    }
    Ok(records)
}

/// Import a ChatGPT `conversations.json` export (linearizing the `mapping` tree).
///
/// # Errors
///
/// Returns an I/O or JSON parse error if the export cannot be read.
pub fn import_chatgpt_export(path: &Path) -> std::io::Result<Vec<ConversationRecord>> {
    let text = std::fs::read_to_string(path)?;
    let arr: Vec<serde_json::Value> = serde_json::from_str(&text).map_err(std::io::Error::other)?;
    let mut records = Vec::new();
    for (idx, conv) in arr.into_iter().enumerate() {
        let id = conv
            .get("id")
            .and_then(serde_json::Value::as_str)
            .map_or_else(|| format!("chatgpt_{idx}"), ToOwned::to_owned);
        let Some(mapping) = conv.get("mapping").and_then(serde_json::Value::as_object) else {
            continue;
        };
        let Some(current) = conv.get("current_node").and_then(serde_json::Value::as_str) else {
            continue;
        };
        // Walk backwards from `current_node` to root via `parent`.
        let mut chain = Vec::new();
        let mut cursor = Some(current);
        let mut visited = HashSet::new();
        while let Some(node_id) = cursor {
            if !visited.insert(node_id.to_owned()) {
                break;
            }
            let Some(node) = mapping.get(node_id) else {
                break;
            };
            if let Some(msg) = node.get("message") {
                let role_s = msg
                    .get("author")
                    .and_then(|a| a.get("role"))
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or("");
                let role = match role_s {
                    "user" => Some(ChatRole::User),
                    "assistant" => Some(ChatRole::Assistant),
                    "system" => Some(ChatRole::System),
                    _ => None,
                };
                if let Some(r) = role {
                    let parts = msg
                        .get("content")
                        .and_then(|c| c.get("parts"))
                        .and_then(serde_json::Value::as_array);
                    if let Some(parts) = parts {
                        let joined: String = parts
                            .iter()
                            .filter_map(serde_json::Value::as_str)
                            .collect::<Vec<_>>()
                            .join("\n");
                        let trimmed = joined.trim();
                        if !trimmed.is_empty() {
                            chain.push(ChatTurn {
                                role: r,
                                content: trimmed.to_owned(),
                                reasoning: None,
                            });
                        }
                    }
                }
            }
            cursor = node.get("parent").and_then(serde_json::Value::as_str);
        }
        chain.reverse();
        if !chain.is_empty() {
            let mut rec = ConversationRecord {
                conversation_id: id,
                source_model: "chatgpt".to_owned(),
                timestamp: None,
                domain_tags: Vec::new(),
                turns: chain,
                quality_score: 1.0,
                verification: VerificationStatus::Unverified,
            };
            scrub_record(&mut rec);
            records.push(rec);
        }
    }
    Ok(records)
}

/// Import a Gemini JSON conversation export (array of `{id, messages: [{role, content}]}`
/// or `{contents: [{role, parts: [{text}]}]}`).
///
/// # Errors
///
/// Returns an I/O or JSON parse error if the export cannot be read.
pub fn import_gemini_export(path: &Path) -> std::io::Result<Vec<ConversationRecord>> {
    let text = std::fs::read_to_string(path)?;
    let root: serde_json::Value = serde_json::from_str(&text).map_err(std::io::Error::other)?;
    let list = match root {
        serde_json::Value::Array(items) => items,
        other => vec![other],
    };
    let mut records = Vec::new();
    for (idx, conv) in list.into_iter().enumerate() {
        let id = conv
            .get("id")
            .and_then(serde_json::Value::as_str)
            .map_or_else(|| format!("gemini_{idx}"), ToOwned::to_owned);
        let mut turns = Vec::new();
        let items = conv
            .get("contents")
            .or_else(|| conv.get("messages"))
            .and_then(serde_json::Value::as_array);
        if let Some(items) = items {
            for msg in items {
                let role_s = msg
                    .get("role")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or("");
                let role = match role_s {
                    "user" | "human" => ChatRole::User,
                    "model" | "assistant" => ChatRole::Assistant,
                    "system" => ChatRole::System,
                    _ => continue,
                };
                let body = if let Some(s) = msg.get("content").and_then(serde_json::Value::as_str) {
                    s.to_owned()
                } else if let Some(parts) = msg.get("parts").and_then(serde_json::Value::as_array) {
                    parts
                        .iter()
                        .filter_map(|p| p.get("text").and_then(serde_json::Value::as_str))
                        .collect::<Vec<_>>()
                        .join("\n")
                } else {
                    String::new()
                };
                let trimmed = body.trim();
                if !trimmed.is_empty() {
                    turns.push(ChatTurn {
                        role,
                        content: trimmed.to_owned(),
                        reasoning: None,
                    });
                }
            }
        }
        if !turns.is_empty() {
            let mut rec = ConversationRecord {
                conversation_id: id,
                source_model: "gemini".to_owned(),
                timestamp: None,
                domain_tags: Vec::new(),
                turns,
                quality_score: 1.0,
                verification: VerificationStatus::Unverified,
            };
            scrub_record(&mut rec);
            records.push(rec);
        }
    }
    Ok(records)
}

/// Walk local Atlas repositories (e.g. `kwavers`, `asclepius`, `aequitas`, `coeus`)
/// and extract clean `.rs` and `.md` seed documents as [`ConversationRecord`]s.
///
/// # Errors
///
/// Returns an I/O error if a directory traversal fails.
pub fn mine_atlas_corpus(
    repo_root: &Path,
    repo_name: &str,
    max_files: usize,
) -> std::io::Result<Vec<ConversationRecord>> {
    let mut files = Vec::new();
    collect_corpus_files(repo_root, &mut files, max_files, 0, 16)?;
    let mut records = Vec::new();
    let domain_map: HashMap<&str, DomainTag> = [
        ("kwavers", DomainTag::Ultrasound),
        ("asclepius", DomainTag::Biology),
        ("aequitas", DomainTag::Physics),
        ("coeus", DomainTag::Rust),
    ]
    .into_iter()
    .collect();
    let primary_tag = domain_map
        .get(repo_name)
        .copied()
        .unwrap_or(DomainTag::Rust);

    const MAX_CORPUS_FILE_BYTES: u64 = 64 * 1024;
    for (idx, file_path) in files.into_iter().enumerate() {
        let Ok(meta) = std::fs::symlink_metadata(&file_path) else {
            continue;
        };
        if !meta.file_type().is_file() || meta.len() > MAX_CORPUS_FILE_BYTES {
            continue;
        }
        let Ok(content) = std::fs::read_to_string(&file_path) else {
            continue;
        };
        let trimmed = content.trim();
        if trimmed.len() < 80 || trimmed.len() > 24_000 {
            continue;
        }
        let rel = scrub_secrets_and_pii(
            &file_path
                .strip_prefix(repo_root)
                .unwrap_or(&file_path)
                .display()
                .to_string(),
        );
        let ext = file_path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("txt");
        let assistant_body = if ext == "rs" {
            format!("```rust\n{trimmed}\n```")
        } else {
            trimmed.to_owned()
        };
        let mut tags = vec![primary_tag];
        if ext == "rs" && primary_tag != DomainTag::Rust {
            tags.push(DomainTag::Rust);
        }
        let mut rec = ConversationRecord {
            conversation_id: format!("atlas_{repo_name}_{idx}"),
            source_model: format!("atlas:{repo_name}"),
            timestamp: None,
            domain_tags: tags,
            turns: vec![
                ChatTurn {
                    role: ChatRole::User,
                    content: format!(
                        "Provide the implementation or documentation for `{repo_name}/{rel}`."
                    ),
                    reasoning: None,
                },
                ChatTurn {
                    role: ChatRole::Assistant,
                    content: assistant_body,
                    reasoning: None,
                },
            ],
            quality_score: 1.0,
            verification: VerificationStatus::Unverified,
        };
        scrub_record(&mut rec);
        records.push(rec);
    }
    Ok(records)
}

fn collect_corpus_files(
    dir: &Path,
    out: &mut Vec<std::path::PathBuf>,
    max_files: usize,
    depth: usize,
    max_depth: usize,
) -> std::io::Result<()> {
    if out.len() >= max_files || depth > max_depth {
        return Ok(());
    }
    let dir_meta = if depth == 0 {
        std::fs::metadata(dir)
    } else {
        std::fs::symlink_metadata(dir)
    };
    let Ok(dir_meta) = dir_meta else {
        return Ok(());
    };
    if !dir_meta.file_type().is_dir() {
        return Ok(());
    }
    let mut entries: Vec<_> = std::fs::read_dir(dir)?.collect::<Result<_, _>>()?;
    entries.sort_by_key(|e| e.file_name());
    for entry in entries {
        if out.len() >= max_files {
            break;
        }
        let path = entry.path();
        let name = entry.file_name();
        let name_s = name.to_string_lossy();
        if matches!(
            name_s.as_ref(),
            ".git" | "target" | "node_modules" | ".venv"
        ) {
            continue;
        }
        let Ok(meta) = std::fs::symlink_metadata(&path) else {
            continue;
        };
        if meta.file_type().is_symlink() {
            continue;
        }
        if meta.file_type().is_dir() {
            collect_corpus_files(&path, out, max_files, depth + 1, max_depth)?;
        } else if meta.file_type().is_file()
            && path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| matches!(e, "rs" | "md"))
        {
            out.push(path);
        }
    }
    Ok(())
}
