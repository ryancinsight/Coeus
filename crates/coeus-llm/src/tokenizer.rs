//! Tokenizers (`ByteTokenizer` and HuggingFace `tokenizer.json` BPE loader)
//! and chat template formatting with exact assistant-span loss masking.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::Path;
use thiserror::Error;

/// Errors raised while loading or running a tokenizer.
#[derive(Debug, Error)]
pub enum TokenizerError {
    /// Filesystem I/O failure.
    #[error("tokenizer I/O error: {0}")]
    Io(#[from] std::io::Error),
    /// Invalid `tokenizer.json` schema.
    #[error("invalid tokenizer JSON: {0}")]
    Json(#[from] serde_json::Error),
    /// Unsupported tokenizer configuration.
    #[error("unsupported tokenizer: {0}")]
    Unsupported(String),
}

/// Abstract tokenizer interface for encoding/decoding text.
pub trait Tokenizer: Send + Sync {
    /// Encode `text` into token IDs.
    fn encode(&self, text: &str) -> Vec<usize>;
    /// Decode token IDs back into UTF-8 text (lossy for partial byte sequences).
    fn decode(&self, ids: &[usize]) -> String;
    /// Total vocabulary size including special tokens.
    fn vocab_size(&self) -> usize;
    /// Optional BOS token ID.
    fn bos_token_id(&self) -> Option<usize>;
    /// Optional EOS token ID.
    fn eos_token_id(&self) -> Option<usize>;
}

/// Deterministic byte-level tokenizer (`0..=255` + `BOS=256`, `EOS=257`, `PAD=258`, `USR=259`, `AST=260`, `SYS=261`).
///
/// Requires no external files, making it ideal for tiny scratch model tests,
/// unit benchmarks, and fast end-to-end distillation demos.
#[derive(Debug, Clone, Copy, Default)]
pub struct ByteTokenizer;

impl ByteTokenizer {
    /// Beginning-of-sequence token ID.
    pub const BOS: usize = 256;
    /// End-of-sequence token ID.
    pub const EOS: usize = 257;
    /// Padding token ID.
    pub const PAD: usize = 258;
    /// User turn marker token ID.
    pub const USER: usize = 259;
    /// Assistant turn marker token ID.
    pub const ASSISTANT: usize = 260;
    /// System turn marker token ID.
    pub const SYSTEM: usize = 261;
    /// Total vocabulary size (`262`).
    pub const VOCAB_SIZE: usize = 262;
}

impl Tokenizer for ByteTokenizer {
    fn encode(&self, text: &str) -> Vec<usize> {
        text.bytes().map(usize::from).collect()
    }

    fn decode(&self, ids: &[usize]) -> String {
        let bytes: Vec<u8> = ids.iter().filter_map(|&id| u8::try_from(id).ok()).collect();
        String::from_utf8_lossy(&bytes).into_owned()
    }

    fn vocab_size(&self) -> usize {
        Self::VOCAB_SIZE
    }

    fn bos_token_id(&self) -> Option<usize> {
        Some(Self::BOS)
    }

    fn eos_token_id(&self) -> Option<usize> {
        Some(Self::EOS)
    }
}

#[derive(Debug, Deserialize)]
struct HfTokenizerJson {
    #[serde(default)]
    added_tokens: Vec<HfAddedToken>,
    #[serde(default)]
    pre_tokenizer: Option<serde_json::Value>,
    model: HfTokenizerModel,
}

#[derive(Debug, Deserialize)]
struct HfAddedToken {
    id: usize,
    content: String,
    #[serde(default)]
    special: bool,
}

#[derive(Debug, Deserialize)]
struct HfTokenizerModel {
    #[serde(default)]
    vocab: HashMap<String, usize>,
    #[serde(default)]
    merges: Vec<MergeEntry>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum MergeEntry {
    Str(String),
    Pair([String; 2]),
}

/// Build the standard GPT-2 / Llama-3 / Qwen 256-entry `byte -> Unicode char` bijection.
fn gpt2_byte_to_char() -> [char; 256] {
    let mut table = ['\0'; 256];
    let mut present = [false; 256];
    for b in (b'!'..=b'~').chain(0xA1u8..=0xACu8).chain(0xAEu8..=0xFFu8) {
        present[b as usize] = true;
        table[b as usize] = b as char;
    }
    let mut next_cp = 256u32;
    for b in 0u16..256 {
        if !present[b as usize] {
            if let Some(ch) = char::from_u32(next_cp) {
                table[b as usize] = ch;
            }
            next_cp += 1;
        }
    }
    table
}

/// Build the inverse `Unicode char -> byte` map for ByteLevel BPE decoding.
fn gpt2_char_to_byte() -> HashMap<char, u8> {
    let b2c = gpt2_byte_to_char();
    let mut out = HashMap::with_capacity(256);
    for (b, ch) in b2c.into_iter().enumerate() {
        if let Ok(byte) = u8::try_from(b) {
            out.insert(ch, byte);
        }
    }
    out
}

/// Return the byte length of a GPT-2 / Llama-3 / Qwen English contraction
/// (`'s`, `'t`, `'re`, `'ve`, `'m`, `'ll`, `'d`, case-insensitive) at the start of `s`.
fn contraction_prefix_len(s: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    if bytes.first() != Some(&b'\'') || bytes.len() < 2 {
        return None;
    }
    let c1 = bytes[1].to_ascii_lowercase();
    if bytes.len() >= 3 {
        let c2 = bytes[2].to_ascii_lowercase();
        if matches!((c1, c2), (b'r' | b'v', b'e') | (b'l', b'l')) {
            return Some(3);
        }
    }
    if matches!(c1, b's' | b't' | b'm' | b'd') {
        return Some(2);
    }
    None
}

fn is_code_punct(c: char) -> bool {
    !c.is_alphanumeric() && !c.is_whitespace()
}

/// Pre-tokenization splitting rule used by [`BpeTokenizer`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PreTokenizerMode {
    /// Qwen2 / Qwen2.5 / Qwen3 (`\p{N}` single-digit, optional leading punct/space on letters).
    Qwen,
    /// Llama-3 / cl100k (`\p{N}{1,3}` up to 3 digits, optional leading punct/space on letters).
    Llama3,
    /// GPT-2 ByteLevel (` ?\p{L}+`, ` ?\p{N}+`, ` ?[^\s\p{L}\p{N}]+`).
    Gpt2,
}

fn is_combining_mark(c: char) -> bool {
    matches!(
        c as u32,
        0x0300..=0x036F
            | 0x1AB0..=0x1AFF
            | 0x1DC0..=0x1DFF
            | 0x20D0..=0x20FF
            | 0xFE20..=0xFE2F
    )
}

#[inline]
fn is_letter_or_mark(c: char) -> bool {
    c.is_alphabetic() || is_combining_mark(c)
}

#[inline]
fn is_punct_non_ws(c: char) -> bool {
    !c.is_whitespace() && !is_letter_or_mark(c) && !c.is_numeric()
}

fn collect_pretokenizer_regexes(val: &serde_json::Value, out: &mut Vec<String>) {
    match val {
        serde_json::Value::Object(map) => {
            if let Some(serde_json::Value::String(r)) = map.get("Regex") {
                out.push(r.clone());
            }
            for v in map.values() {
                collect_pretokenizer_regexes(v, out);
            }
        }
        serde_json::Value::Array(arr) => {
            for v in arr {
                collect_pretokenizer_regexes(v, out);
            }
        }
        _ => {}
    }
}

fn detect_pretokenizer_mode(
    pre_tokenizer: Option<&serde_json::Value>,
    token_to_id: &HashMap<String, usize>,
) -> PreTokenizerMode {
    if let Some(pt) = pre_tokenizer {
        let mut regexes = Vec::new();
        collect_pretokenizer_regexes(pt, &mut regexes);
        for pat in &regexes {
            if pat.contains(r"\p{N}{1,3}") {
                return PreTokenizerMode::Llama3;
            }
            if pat.contains(r"[^\r\n\p{L}\p{N}]?") {
                return PreTokenizerMode::Qwen;
            }
            if pat.contains(r" ?\p{L}+") && pat.contains(r" ?\p{N}+") {
                return PreTokenizerMode::Gpt2;
            }
        }
    }
    if token_to_id.contains_key("<|start_header_id|>")
        || token_to_id.contains_key("<|begin_of_text|>")
    {
        return PreTokenizerMode::Llama3;
    }
    if token_to_id.contains_key("<|im_start|>") || token_to_id.contains_key("<|im_end|>") {
        return PreTokenizerMode::Qwen;
    }
    PreTokenizerMode::Gpt2
}

/// Exact pure-Rust implementation of the Qwen2/Qwen3 and Llama-3 regex pre-tokenizer:
///
/// `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}{1,max_digits}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
fn qwen_or_llama3_pretokenize(text: &str, max_digits: usize) -> Vec<&str> {
    let mut chunks = Vec::new();
    let mut idx = 0usize;
    let len = text.len();

    while idx < len {
        let rest = &text[idx..];
        // Alt 1: (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if let Some(clen) = contraction_prefix_len(rest) {
            chunks.push(&text[idx..idx + clen]);
            idx += clen;
            continue;
        }
        let mut it = rest.char_indices();
        let Some((_, c0)) = it.next() else {
            break;
        };
        let c0_end = idx + c0.len_utf8();

        // Alt 2a: [\p{L}\p{M}]+
        if is_letter_or_mark(c0) {
            let mut end = c0_end;
            for (rel, ch) in it {
                if is_letter_or_mark(ch) {
                    end = idx + rel + ch.len_utf8();
                } else {
                    break;
                }
            }
            chunks.push(&text[idx..end]);
            idx = end;
            continue;
        }

        // Alt 2b: [^\r\n\p{L}\p{N}][\p{L}\p{M}]+
        if c0 != '\r' && c0 != '\n' && !c0.is_alphabetic() && !c0.is_numeric() {
            let mut peek_it = text[c0_end..].char_indices();
            if let Some((_, c1)) = peek_it.next() {
                if is_letter_or_mark(c1) {
                    let mut end = c0_end + c1.len_utf8();
                    for (rel, ch) in peek_it {
                        if is_letter_or_mark(ch) {
                            end = c0_end + rel + ch.len_utf8();
                        } else {
                            break;
                        }
                    }
                    chunks.push(&text[idx..end]);
                    idx = end;
                    continue;
                }
            }
        }

        // Alt 3: \p{N} (Qwen: max_digits=1) or \p{N}{1,3} (Llama3: max_digits=3)
        if c0.is_numeric() {
            let mut end = c0_end;
            let mut count = 1usize;
            for (rel, ch) in text[c0_end..].char_indices() {
                if count < max_digits && ch.is_numeric() {
                    end = c0_end + rel + ch.len_utf8();
                    count += 1;
                } else {
                    break;
                }
            }
            chunks.push(&text[idx..end]);
            idx = end;
            continue;
        }

        // Alt 4: ` ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*`
        let alt4_start = if c0 == ' ' {
            text[c0_end..]
                .chars()
                .next()
                .filter(|&c1| is_punct_non_ws(c1))
                .map(|_| c0_end)
        } else if is_punct_non_ws(c0) {
            Some(idx)
        } else {
            None
        };
        if let Some(pstart) = alt4_start {
            let mut end = pstart;
            let mut p_it = text[pstart..].char_indices().peekable();
            while let Some(&(rel, ch)) = p_it.peek() {
                if is_punct_non_ws(ch) {
                    end = pstart + rel + ch.len_utf8();
                    p_it.next();
                } else {
                    break;
                }
            }
            while let Some(&(rel, ch)) = p_it.peek() {
                if ch == '\r' || ch == '\n' {
                    end = pstart + rel + ch.len_utf8();
                    p_it.next();
                } else {
                    break;
                }
            }
            chunks.push(&text[idx..end]);
            idx = end;
            continue;
        }

        // Alt 5: \s*[\r\n]+, Alt 6: \s+(?!\S), Alt 7: \s+
        if c0.is_whitespace() {
            let mut ws_end = c0_end;
            let mut last_nl_end: Option<usize> = if c0 == '\r' || c0 == '\n' {
                Some(c0_end)
            } else {
                None
            };
            let mut prev_ws_end = idx;
            let mut ws_count = 1usize;
            for (rel, ch) in text[c0_end..].char_indices() {
                if ch.is_whitespace() {
                    prev_ws_end = ws_end;
                    ws_end = c0_end + rel + ch.len_utf8();
                    ws_count += 1;
                    if ch == '\r' || ch == '\n' {
                        last_nl_end = Some(ws_end);
                    }
                } else {
                    break;
                }
            }
            let end = if let Some(nl_end) = last_nl_end {
                nl_end
            } else if ws_end < len && ws_count >= 2 {
                // \s+(?!\S) stops one whitespace char before the following \S.
                prev_ws_end
            } else {
                ws_end
            };
            chunks.push(&text[idx..end]);
            idx = end;
            continue;
        }

        // Unreachable fallback: advance by one char to guarantee progress.
        chunks.push(&text[idx..c0_end]);
        idx = c0_end;
    }
    chunks
}

/// Split text into GPT-2 / Llama-3 / Qwen style pre-tokenization chunks.
pub(crate) fn byte_level_pretokenize_with_mode(text: &str, mode: PreTokenizerMode) -> Vec<&str> {
    match mode {
        PreTokenizerMode::Qwen => qwen_or_llama3_pretokenize(text, 1),
        PreTokenizerMode::Llama3 => qwen_or_llama3_pretokenize(text, 3),
        PreTokenizerMode::Gpt2 => byte_level_pretokenize_gpt2(text),
    }
}

fn byte_level_pretokenize_gpt2(text: &str) -> Vec<&str> {
    let mut chunks = Vec::new();
    let mut idx = 0usize;
    let len = text.len();

    while idx < len {
        let rest = &text[idx..];
        if let Some(clen) = contraction_prefix_len(rest) {
            chunks.push(&text[idx..idx + clen]);
            idx += clen;
            continue;
        }
        let Some(ch) = rest.chars().next() else {
            break;
        };
        let mut end = idx + ch.len_utf8();
        let mut chars = text[end..].char_indices().peekable();

        if ch == ' ' {
            if let Some(&(rel, next)) = chars.peek() {
                if next.is_alphabetic() {
                    while let Some(&(r, c)) = chars.peek() {
                        if c.is_alphabetic() {
                            end = idx + ch.len_utf8() + r + c.len_utf8();
                            chars.next();
                        } else {
                            break;
                        }
                    }
                    chunks.push(&text[idx..end]);
                    idx = end;
                    continue;
                }
                if next.is_ascii_digit() {
                    let mut count = 0usize;
                    while count < 3 {
                        if let Some(&(r, c)) = chars.peek() {
                            if c.is_ascii_digit() {
                                end = idx + ch.len_utf8() + r + c.len_utf8();
                                chars.next();
                                count += 1;
                            } else {
                                break;
                            }
                        } else {
                            break;
                        }
                    }
                    chunks.push(&text[idx..end]);
                    idx = end;
                    continue;
                }
                if is_code_punct(next)
                    && contraction_prefix_len(&text[idx + ch.len_utf8() + rel..]).is_none()
                {
                    let base = idx + ch.len_utf8();
                    while let Some(&(r, c)) = chars.peek() {
                        if is_code_punct(c) {
                            if end > base && contraction_prefix_len(&text[base + r..]).is_some() {
                                break;
                            }
                            end = base + r + c.len_utf8();
                            chars.next();
                        } else {
                            break;
                        }
                    }
                    chunks.push(&text[idx..end]);
                    idx = end;
                    continue;
                }
                if next == ' ' {
                    let base = idx + ch.len_utf8();
                    while let Some(&(r, c)) = chars.peek() {
                        if c == ' ' {
                            end = base + r + c.len_utf8();
                            chars.next();
                        } else {
                            break;
                        }
                    }
                    // If followed by an attachable char (letter, digit, or non-contraction
                    // punctuation), leave one space attached to that following token.
                    if end - idx > 1 {
                        if let Some(&(r, after)) = chars.peek() {
                            let is_attachable = after.is_alphabetic()
                                || after.is_ascii_digit()
                                || (is_code_punct(after)
                                    && contraction_prefix_len(&text[base + r..]).is_none());
                            if is_attachable {
                                end -= 1;
                            }
                        }
                    }
                    chunks.push(&text[idx..end]);
                    idx = end;
                    continue;
                }
            }
            chunks.push(&text[idx..end]);
            idx = end;
        } else if ch == '\r' || ch == '\n' {
            let base = end;
            while let Some(&(r, c)) = chars.peek() {
                if c == '\r' || c == '\n' {
                    end = base + r + c.len_utf8();
                    chars.next();
                } else {
                    break;
                }
            }
            chunks.push(&text[idx..end]);
            idx = end;
        } else if ch.is_alphabetic() {
            let base = end;
            while let Some(&(r, c)) = chars.peek() {
                if c.is_alphabetic() {
                    end = base + r + c.len_utf8();
                    chars.next();
                } else {
                    break;
                }
            }
            chunks.push(&text[idx..end]);
            idx = end;
        } else if ch.is_ascii_digit() {
            let base = end;
            let mut count = 1usize;
            while count < 3 {
                if let Some(&(r, c)) = chars.peek() {
                    if c.is_ascii_digit() {
                        end = base + r + c.len_utf8();
                        chars.next();
                        count += 1;
                    } else {
                        break;
                    }
                } else {
                    break;
                }
            }
            chunks.push(&text[idx..end]);
            idx = end;
        } else if ch.is_whitespace() {
            let base = end;
            while let Some(&(r, c)) = chars.peek() {
                if c.is_whitespace() && c != '\r' && c != '\n' && c != ' ' {
                    end = base + r + c.len_utf8();
                    chars.next();
                } else {
                    break;
                }
            }
            chunks.push(&text[idx..end]);
            idx = end;
        } else {
            let base = end;
            while let Some(&(r, c)) = chars.peek() {
                if is_code_punct(c) && contraction_prefix_len(&text[base + r..]).is_none() {
                    end = base + r + c.len_utf8();
                    chars.next();
                } else {
                    break;
                }
            }
            chunks.push(&text[idx..end]);
            idx = end;
        }
    }
    chunks
}

/// Pure-Rust ByteLevel BPE tokenizer loaded from a standard HuggingFace `tokenizer.json`.
#[derive(Debug, Clone)]
pub struct BpeTokenizer {
    token_to_id: HashMap<String, usize>,
    id_to_token: Vec<String>,
    merge_ranks: HashMap<(String, String), usize>,
    special_tokens: Vec<(String, usize)>,
    byte_to_char: [char; 256],
    char_to_byte: HashMap<char, u8>,
    use_byte_level: bool,
    pre_tokenizer_mode: PreTokenizerMode,
    bos_id: Option<usize>,
    eos_id: Option<usize>,
    unk_id: Option<usize>,
}

impl BpeTokenizer {
    /// Load a BPE tokenizer from a HuggingFace `tokenizer.json` file.
    ///
    /// # Errors
    ///
    /// Returns [`TokenizerError`] on I/O, JSON, or schema failure.
    pub fn from_hf_json(path: &Path) -> Result<Self, TokenizerError> {
        let text = std::fs::read_to_string(path)?;
        Self::from_hf_json_str(&text)
    }

    /// Parse a HuggingFace `tokenizer.json` payload from a string.
    ///
    /// # Errors
    ///
    /// Returns [`TokenizerError`] on JSON or schema failure.
    pub fn from_hf_json_str(json: &str) -> Result<Self, TokenizerError> {
        let parsed: HfTokenizerJson = serde_json::from_str(json)?;
        let mut token_to_id = parsed.model.vocab;
        let mut special_tokens = Vec::new();
        let mut bos_id = None;
        let mut best_eos: Option<(usize, usize)> = None;
        let mut unk_id = None;

        let eos_rank = |tok: &str| -> Option<usize> {
            match tok {
                "<|eot_id|>" => Some(0),
                "<|im_end|>" => Some(1),
                "<|end_of_text|>" => Some(2),
                "<|endoftext|>" => Some(3),
                "</s>" => Some(4),
                "<eos>" => Some(5),
                _ => None,
            }
        };

        for added in parsed.added_tokens {
            token_to_id.insert(added.content.clone(), added.id);
            // Match ALL added tokens (special or non-special like `<think>`/`</think>`) atomically.
            special_tokens.push((added.content.clone(), added.id));
            if added.special {
                match added.content.as_str() {
                    "<|begin_of_text|>" | "<s>" | "<bos>" => bos_id = Some(added.id),
                    "<unk>" | "<|unk|>" => unk_id = Some(added.id),
                    other => {
                        if let Some(rank) = eos_rank(other) {
                            if best_eos.is_none_or(|(best_r, _)| rank < best_r) {
                                best_eos = Some((rank, added.id));
                            }
                        }
                    }
                }
            }
        }
        let mut eos_id = best_eos.map(|(_, id)| id);
        if eos_id.is_none() {
            for candidate in [
                "<|eot_id|>",
                "<|im_end|>",
                "<|end_of_text|>",
                "<|endoftext|>",
                "</s>",
                "<eos>",
            ] {
                if let Some(&id) = token_to_id.get(candidate) {
                    eos_id = Some(id);
                    break;
                }
            }
        }
        if unk_id.is_none() {
            unk_id = token_to_id.get("<unk>").copied();
        }
        // Sort longest-first so greedy added/special token matching is unambiguous.
        special_tokens.sort_by_key(|b| std::cmp::Reverse(b.0.len()));

        const MAX_VOCAB_ID: usize = 2_000_000;
        let max_id = token_to_id.values().copied().max().unwrap_or(0);
        if max_id > MAX_VOCAB_ID {
            return Err(TokenizerError::Unsupported(format!(
                "vocabulary token id {max_id} exceeds safety cap {MAX_VOCAB_ID}"
            )));
        }
        let mut id_to_token = vec![String::new(); max_id + 1];
        for (tok, &id) in &token_to_id {
            if id < id_to_token.len() {
                id_to_token[id] = tok.clone();
            }
        }

        let mut merge_ranks = HashMap::with_capacity(parsed.model.merges.len());
        for (rank, entry) in parsed.model.merges.into_iter().enumerate() {
            let (a, b) = match entry {
                MergeEntry::Str(s) => {
                    let Some((a, b)) = s.split_once(' ') else {
                        continue;
                    };
                    (a.to_owned(), b.to_owned())
                }
                MergeEntry::Pair([a, b]) => (a, b),
            };
            merge_ranks.insert((a, b), rank);
        }

        let use_byte_level = token_to_id.contains_key("Ġ") || token_to_id.contains_key("Ċ");
        let pre_tokenizer_mode =
            detect_pretokenizer_mode(parsed.pre_tokenizer.as_ref(), &token_to_id);

        Ok(Self {
            token_to_id,
            id_to_token,
            merge_ranks,
            special_tokens,
            byte_to_char: gpt2_byte_to_char(),
            char_to_byte: gpt2_char_to_byte(),
            use_byte_level,
            pre_tokenizer_mode,
            bos_id,
            eos_id,
            unk_id,
        })
    }

    /// Return the detected [`PreTokenizerMode`] for this tokenizer.
    #[must_use]
    pub const fn pre_tokenizer_mode(&self) -> PreTokenizerMode {
        self.pre_tokenizer_mode
    }

    /// Infer the canonical [`ChatTemplate`] from the tokenizer's special vocabulary.
    #[must_use]
    pub fn suggested_chat_template(&self) -> Option<ChatTemplate> {
        if self.token_to_id.contains_key("<|im_start|>") {
            Some(ChatTemplate::ChatMl)
        } else if self.token_to_id.contains_key("<|start_header_id|>") {
            Some(ChatTemplate::Llama3)
        } else {
            None
        }
    }

    fn encode_bpe_segment(&self, segment: &str) -> Vec<usize> {
        if segment.is_empty() {
            return Vec::new();
        }
        let mut symbols: Vec<String> = segment.chars().map(|c| c.to_string()).collect();
        while symbols.len() >= 2 {
            let mut best_idx = None;
            let mut best_rank = usize::MAX;
            for i in 0..symbols.len() - 1 {
                let key = (symbols[i].clone(), symbols[i + 1].clone());
                if let Some(&rank) = self.merge_ranks.get(&key) {
                    if rank < best_rank {
                        best_rank = rank;
                        best_idx = Some(i);
                    }
                }
            }
            let Some(idx) = best_idx else {
                break;
            };
            let merged = format!("{}{}", symbols[idx], symbols[idx + 1]);
            symbols[idx] = merged;
            symbols.remove(idx + 1);
        }

        let mut ids = Vec::with_capacity(symbols.len());
        for s in symbols {
            if let Some(&id) = self.token_to_id.get(&s) {
                ids.push(id);
            } else if let Some(unk) = self.unk_id {
                ids.push(unk);
            }
        }
        ids
    }
}

impl Tokenizer for BpeTokenizer {
    fn encode(&self, text: &str) -> Vec<usize> {
        let mut out = Vec::new();
        let mut rest = text;
        while !rest.is_empty() {
            let mut found_special: Option<(&str, usize)> = None;
            for (tok, id) in &self.special_tokens {
                if !tok.is_empty() && rest.starts_with(tok.as_str()) {
                    found_special = Some((tok.as_str(), *id));
                    break;
                }
            }
            if let Some((tok, id)) = found_special {
                out.push(id);
                rest = &rest[tok.len()..];
                continue;
            }
            // Find the earliest upcoming special/added token boundary.
            let next_pos = self
                .special_tokens
                .iter()
                .filter(|(tok, _)| !tok.is_empty())
                .filter_map(|(tok, _)| rest.find(tok.as_str()))
                .min()
                .unwrap_or(rest.len());
            let chunk = &rest[..next_pos];
            if self.use_byte_level {
                for piece in byte_level_pretokenize_with_mode(chunk, self.pre_tokenizer_mode) {
                    let mapped: String = piece
                        .bytes()
                        .map(|b| self.byte_to_char[b as usize])
                        .collect();
                    out.extend(self.encode_bpe_segment(&mapped));
                }
            } else {
                out.extend(self.encode_bpe_segment(chunk));
            }
            rest = &rest[next_pos..];
        }
        out
    }

    fn decode(&self, ids: &[usize]) -> String {
        if self.use_byte_level {
            let mut raw = String::new();
            let mut bytes = Vec::new();
            let flush = |b: &mut Vec<u8>, out: &mut String| {
                if !b.is_empty() {
                    out.push_str(&String::from_utf8_lossy(b));
                    b.clear();
                }
            };
            for &id in ids {
                if let Some(tok) = self.id_to_token.get(id) {
                    if self
                        .special_tokens
                        .iter()
                        .any(|(s, sid)| *sid == id && s == tok)
                    {
                        flush(&mut bytes, &mut raw);
                        raw.push_str(tok);
                    } else {
                        for ch in tok.chars() {
                            if let Some(&byte) = self.char_to_byte.get(&ch) {
                                bytes.push(byte);
                            } else {
                                flush(&mut bytes, &mut raw);
                                raw.push(ch);
                            }
                        }
                    }
                }
            }
            flush(&mut bytes, &mut raw);
            raw
        } else {
            let mut s = String::new();
            for &id in ids {
                if let Some(tok) = self.id_to_token.get(id) {
                    s.push_str(tok);
                }
            }
            s
        }
    }

    fn vocab_size(&self) -> usize {
        self.id_to_token.len()
    }

    fn bos_token_id(&self) -> Option<usize> {
        self.bos_id
    }

    fn eos_token_id(&self) -> Option<usize> {
        self.eos_id
    }
}

/// Speaker role in a multi-turn conversation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ChatRole {
    /// System prompt instructions (masked from loss).
    System,
    /// User message (masked from loss).
    User,
    /// Assistant response (unmasked for distillation/SFT loss).
    Assistant,
}

/// Single conversation turn with optional chain-of-thought reasoning trace.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatTurn {
    /// Speaker role.
    pub role: ChatRole,
    /// Message text content.
    pub content: String,
    /// Optional reasoning/thinking trace (emitted inside `<think>...</think>` when present).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<String>,
}

/// Tokenized conversation with next-token targets and an exact assistant-only loss mask.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EncodedConversation {
    /// Input token sequence `[0..L-1]`.
    pub input_ids: Vec<usize>,
    /// Shifted next-token targets `[1..L]`.
    pub target_ids: Vec<usize>,
    /// `true` strictly at positions predicting assistant turn tokens.
    pub assistant_mask: Vec<bool>,
}

/// Prompt formatting template for multi-turn chat encoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ChatTemplate {
    /// Qwen2.5 / Qwen3 ChatML format (`<|im_start|>role\n...<|im_end|>\n`).
    #[default]
    ChatMl,
    /// Llama-3 header format.
    Llama3,
    /// Minimal tagged format ideal for [`ByteTokenizer`] scratch tests.
    Plain,
}

impl ChatTemplate {
    /// Encode a multi-turn conversation, returning shifted `(input_ids, target_ids, assistant_mask)`
    /// where only assistant turn tokens have `assistant_mask[i] == true`.
    #[must_use]
    pub fn encode_conversation(
        &self,
        turns: &[ChatTurn],
        tokenizer: &dyn Tokenizer,
    ) -> EncodedConversation {
        let mut tokens = Vec::new();
        let mut is_assistant = Vec::new();

        // ChatML (Qwen2.5/Qwen3) does not prepend a separate BOS token.
        if !matches!(self, Self::ChatMl) {
            if let Some(bos) = tokenizer.bos_token_id() {
                tokens.push(bos);
                is_assistant.push(false);
            }
        }

        for turn in turns {
            let (prefix, suffix, trailing_masked) = match self {
                Self::ChatMl => {
                    let role = match turn.role {
                        ChatRole::System => "system",
                        ChatRole::User => "user",
                        ChatRole::Assistant => "assistant",
                    };
                    (
                        format!("<|im_start|>{role}\n"),
                        "<|im_end|>".to_owned(),
                        "\n",
                    )
                }
                Self::Llama3 => {
                    let role = match turn.role {
                        ChatRole::System => "system",
                        ChatRole::User => "user",
                        ChatRole::Assistant => "assistant",
                    };
                    (
                        format!("<|start_header_id|>{role}<|end_header_id|>\n\n"),
                        "<|eot_id|>".to_owned(),
                        "",
                    )
                }
                Self::Plain => {
                    let tag = match turn.role {
                        ChatRole::System => "SYS: ",
                        ChatRole::User => "USR: ",
                        ChatRole::Assistant => "AST: ",
                    };
                    (tag.to_owned(), "\n".to_owned(), "")
                }
            };

            let prefix_ids = tokenizer.encode(&prefix);
            let mut body_text = String::new();
            if turn.role == ChatRole::Assistant {
                if let Some(ref think) = turn.reasoning {
                    if !think.is_empty() {
                        body_text.push_str("<think>\n");
                        body_text.push_str(think);
                        body_text.push_str("\n</think>\n");
                    }
                }
            }
            body_text.push_str(&turn.content);
            let body_ids = tokenizer.encode(&body_text);
            let suffix_ids = tokenizer.encode(&suffix);
            let trail_ids = if trailing_masked.is_empty() {
                Vec::new()
            } else {
                tokenizer.encode(trailing_masked)
            };

            let train_turn = turn.role == ChatRole::Assistant;
            tokens.extend(prefix_ids.iter().copied());
            is_assistant.extend(std::iter::repeat_n(false, prefix_ids.len()));
            tokens.extend(body_ids.iter().copied());
            is_assistant.extend(std::iter::repeat_n(train_turn, body_ids.len()));
            tokens.extend(suffix_ids.iter().copied());
            is_assistant.extend(std::iter::repeat_n(train_turn, suffix_ids.len()));
            tokens.extend(trail_ids.iter().copied());
            is_assistant.extend(std::iter::repeat_n(false, trail_ids.len()));
        }

        if tokens.len() < 2 {
            return EncodedConversation {
                input_ids: Vec::new(),
                target_ids: Vec::new(),
                assistant_mask: Vec::new(),
            };
        }

        let input_ids = tokens[..tokens.len() - 1].to_vec();
        let target_ids = tokens[1..].to_vec();
        let assistant_mask = is_assistant[1..].to_vec();
        EncodedConversation {
            input_ids,
            target_ids,
            assistant_mask,
        }
    }
}
