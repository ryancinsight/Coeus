//! Native HuggingFace `safetensors` reader and writer (single-file and sharded).
//!
//! Supports validated loading and dtype conversion of `F32`, `F64`, `F16`, and
//! `BF16` tensors into any `T: Float + FloatElement` without arbitrary byte
//! reinterpretation (the only `unsafe` cast is an exact `TypeId`-checked slice
//! identity cast for direct LE-byte encoding).

use crate::checkpoint::{StateDict, StateLimits};
use crate::Tensor;
use coeus_core::{ComputeBackend, Float, FloatElement, NumericElement, Storage};
use eunomia::{Bf16, F16};
use serde::de::{MapAccess, Visitor};
use serde::{Deserialize, Deserializer};
use std::any::{Any, TypeId};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt;
use std::fs::File;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Component, Path};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;
use thiserror::Error;

/// Errors raised while reading, validating, or writing `safetensors` files.
#[derive(Debug, Error)]
pub enum SafetensorsError {
    /// Underlying filesystem or stream I/O failure.
    #[error("safetensors I/O error: {0}")]
    Io(#[from] std::io::Error),
    /// Malformed JSON header or sharded index file.
    #[error("invalid safetensors JSON: {0}")]
    Json(#[from] serde_json::Error),
    /// Header, offset, dtype, shape, or limit validation failure.
    #[error("invalid safetensors archive: {0}")]
    InvalidFormat(String),
    /// Unsupported tensor dtype tag in the safetensors header.
    #[error("unsupported safetensors dtype '{0}'")]
    UnsupportedDtype(String),
    /// Target tensor backend allocation or transfer failure.
    #[error("backend tensor error: {0}")]
    Backend(String),
}

/// Metadata entry for one tensor in a `safetensors` header.
#[derive(Debug, Clone, Deserialize)]
pub struct SafetensorsEntry {
    /// Dtype string (`"F32"`, `"F64"`, `"F16"`, `"BF16"`, etc.).
    pub dtype: String,
    /// Tensor dimensions.
    pub shape: Vec<usize>,
    /// Half-open byte range `[start, end)` relative to the start of the data section.
    pub data_offsets: [usize; 2],
}

/// Parsed metadata summary of a `safetensors` file header (without loading weights).
#[derive(Debug, Clone)]
pub struct SafetensorsHeader {
    /// Optional `__metadata__` string map.
    pub metadata: HashMap<String, String>,
    /// Tensor metadata keyed by tensor name.
    pub tensors: BTreeMap<String, SafetensorsEntry>,
    /// Byte length of the JSON header itself.
    pub header_len: u64,
    /// Byte length of the tensor data section following the header.
    pub data_len: u64,
}

struct UniqueStringMap(BTreeMap<String, String>);

impl<'de> Deserialize<'de> for UniqueStringMap {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct UniqueStringMapVisitor;

        impl<'de> Visitor<'de> for UniqueStringMapVisitor {
            type Value = UniqueStringMap;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a JSON object mapping unique tensor names to shard paths")
            }

            fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
            where
                A: MapAccess<'de>,
            {
                let mut out = BTreeMap::new();
                while let Some((key, value)) = map.next_entry::<String, String>()? {
                    if out.insert(key.clone(), value).is_some() {
                        return Err(serde::de::Error::custom(format!(
                            "duplicate weight_map key '{key}'"
                        )));
                    }
                }
                Ok(UniqueStringMap(out))
            }
        }

        deserializer.deserialize_map(UniqueStringMapVisitor)
    }
}

fn deserialize_unique_weight_map<'de, D>(
    deserializer: D,
) -> Result<BTreeMap<String, String>, D::Error>
where
    D: Deserializer<'de>,
{
    UniqueStringMap::deserialize(deserializer).map(|m| m.0)
}

#[derive(Debug, Deserialize)]
struct ShardIndexFile {
    #[serde(deserialize_with = "deserialize_unique_weight_map")]
    weight_map: BTreeMap<String, String>,
}

const MAX_HEADER_BYTES: u64 = 100 * 1024 * 1024; // 100 MiB safety cap per HuggingFace spec

fn dtype_byte_width(dtype: &str) -> Result<usize, SafetensorsError> {
    match dtype {
        "F64" | "I64" | "U64" => Ok(8),
        "F32" | "I32" | "U32" => Ok(4),
        "F16" | "BF16" | "I16" | "U16" => Ok(2),
        "I8" | "U8" | "BOOL" => Ok(1),
        other => Err(SafetensorsError::UnsupportedDtype(other.to_owned())),
    }
}

struct UniqueHeaderMap(BTreeMap<String, serde_json::Value>);

impl<'de> Deserialize<'de> for UniqueHeaderMap {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct UniqueMapVisitor;

        impl<'de> Visitor<'de> for UniqueMapVisitor {
            type Value = UniqueHeaderMap;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a JSON object with unique keys")
            }

            fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
            where
                A: MapAccess<'de>,
            {
                let mut out = BTreeMap::new();
                while let Some((key, value)) = map.next_entry::<String, serde_json::Value>()? {
                    if out.insert(key.clone(), value).is_some() {
                        return Err(serde::de::Error::custom(format!(
                            "duplicate header key '{key}'"
                        )));
                    }
                }
                Ok(UniqueHeaderMap(out))
            }
        }

        deserializer.deserialize_map(UniqueMapVisitor)
    }
}

fn is_supported_float_dtype(dtype: &str) -> bool {
    matches!(dtype, "F32" | "F64" | "F16" | "BF16")
}

fn validate_shard_rel_path(shard_name: &str) -> bool {
    if shard_name.is_empty() || shard_name.contains('\\') {
        return false;
    }
    let path = Path::new(shard_name);
    let mut saw_any = false;
    for comp in path.components() {
        if !matches!(comp, Component::Normal(_)) {
            return false;
        }
        saw_any = true;
    }
    saw_any
}

fn validate_and_parse_header(
    file: &mut File,
    limits: StateLimits,
) -> Result<SafetensorsHeader, SafetensorsError> {
    let file_len = file.metadata()?.len();
    if file_len > limits.archive_bytes as u64 {
        return Err(SafetensorsError::InvalidFormat(format!(
            "archive size {file_len} exceeds limit {}",
            limits.archive_bytes
        )));
    }
    if file_len < 8 {
        return Err(SafetensorsError::InvalidFormat(
            "file smaller than 8-byte header length prefix".to_owned(),
        ));
    }

    let mut len_buf = [0u8; 8];
    file.read_exact(&mut len_buf)?;
    let header_len = u64::from_le_bytes(len_buf);
    if header_len == 0 || header_len > MAX_HEADER_BYTES {
        return Err(SafetensorsError::InvalidFormat(format!(
            "invalid header length {header_len}"
        )));
    }
    let data_start = 8u64.checked_add(header_len).ok_or_else(|| {
        SafetensorsError::InvalidFormat("header length overflows file offset".to_owned())
    })?;
    if data_start > file_len {
        return Err(SafetensorsError::InvalidFormat(format!(
            "header ends at {data_start}, past EOF {file_len}"
        )));
    }
    let data_len = file_len - data_start;

    let mut header_bytes = vec![
        0u8;
        usize::try_from(header_len).map_err(|_| {
            SafetensorsError::InvalidFormat("header length does not fit in usize".to_owned())
        })?
    ];
    file.read_exact(&mut header_bytes)?;

    let parsed: UniqueHeaderMap = serde_json::from_slice(&header_bytes)?;
    let raw = parsed.0;
    let mut metadata = HashMap::new();
    let mut tensors = BTreeMap::new();
    let mut intervals: Vec<(usize, usize, String)> = Vec::new();
    let mut total_bytes = 0usize;

    for (key, value) in raw {
        if key == "__metadata__" {
            let map: HashMap<String, String> = serde_json::from_value(value)?;
            metadata = map;
            continue;
        }
        if key.is_empty() || key.len() > limits.name_bytes {
            return Err(SafetensorsError::InvalidFormat(format!(
                "invalid tensor name length for '{key}'"
            )));
        }
        let entry: SafetensorsEntry = serde_json::from_value(value)?;
        if entry.shape.len() > limits.rank {
            return Err(SafetensorsError::InvalidFormat(format!(
                "tensor '{key}' rank {} exceeds limit {}",
                entry.shape.len(),
                limits.rank
            )));
        }
        let width = dtype_byte_width(&entry.dtype)?;
        let numel = entry.shape.iter().try_fold(1usize, |acc, &dim| {
            acc.checked_mul(dim).ok_or_else(|| {
                SafetensorsError::InvalidFormat(format!("tensor '{key}' shape overflows usize"))
            })
        })?;
        let expected_bytes = numel.checked_mul(width).ok_or_else(|| {
            SafetensorsError::InvalidFormat(format!("tensor '{key}' byte size overflows usize"))
        })?;
        let [start, end] = entry.data_offsets;
        if end < start || end - start != expected_bytes {
            return Err(SafetensorsError::InvalidFormat(format!(
                "tensor '{key}' data_offsets [{start}, {end}] do not match expected {expected_bytes} bytes"
            )));
        }
        if end as u64 > data_len {
            return Err(SafetensorsError::InvalidFormat(format!(
                "tensor '{key}' offset end {end} exceeds data section length {data_len}"
            )));
        }
        if expected_bytes > limits.tensor_bytes {
            return Err(SafetensorsError::InvalidFormat(format!(
                "tensor '{key}' size {expected_bytes} exceeds limit {}",
                limits.tensor_bytes
            )));
        }
        total_bytes = total_bytes.checked_add(expected_bytes).ok_or_else(|| {
            SafetensorsError::InvalidFormat("aggregate tensor bytes overflow usize".to_owned())
        })?;
        if total_bytes > limits.total_tensor_bytes {
            return Err(SafetensorsError::InvalidFormat(format!(
                "aggregate tensor bytes {total_bytes} exceed limit {}",
                limits.total_tensor_bytes
            )));
        }
        intervals.push((start, end, key.clone()));
        tensors.insert(key, entry);
    }

    // Reject overlapping/aliased tensor data ranges.
    intervals.sort_unstable_by_key(|(start, end, _)| (*start, *end));
    let mut prev_end = 0usize;
    for (start, end, key) in intervals {
        if start < prev_end {
            return Err(SafetensorsError::InvalidFormat(format!(
                "tensor '{key}' data offset {start} overlaps previous tensor end {prev_end}"
            )));
        }
        prev_end = end;
    }

    if tensors.len() > limits.tensors {
        return Err(SafetensorsError::InvalidFormat(format!(
            "tensor count {} exceeds limit {}",
            tensors.len(),
            limits.tensors
        )));
    }

    Ok(SafetensorsHeader {
        metadata,
        tensors,
        header_len,
        data_len,
    })
}

/// Inspect a `safetensors` file header without loading tensor payloads.
///
/// # Errors
///
/// Returns [`SafetensorsError`] if the file cannot be read or fails validation.
pub fn inspect_safetensors(
    path: &Path,
    limits: StateLimits,
) -> Result<SafetensorsHeader, SafetensorsError> {
    let mut file = File::open(path)?;
    validate_and_parse_header(&mut file, limits)
}

/// Lazily initialized 128 KiB lookup table mapping every BF16 bit pattern to
/// its bit-exact RNE-rounded F16 bit pattern matching
/// `F16::from_f64(Bf16(bits).to_f64()).0`.
fn bf16_to_f16_lut() -> &'static [u16; 65_536] {
    static LUT: OnceLock<Box<[u16; 65_536]>> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut table = vec![0u16; 65_536].into_boxed_slice();
        for (bits, slot) in table.iter_mut().enumerate() {
            let b = u16::try_from(bits).expect("invariant: 0..65536 fits in u16");
            *slot = F16::from_f64(Bf16(b).to_f64()).0;
        }
        table
            .try_into()
            .expect("invariant: boxed slice has exact length 65536")
    })
}

fn decode_bytes_to_float_into<T: Float + FloatElement>(
    dtype: &str,
    raw: &[u8],
    numel: usize,
    out: &mut Vec<T>,
) -> Result<(), SafetensorsError> {
    out.clear();
    out.reserve(numel);
    match dtype {
        "F32" => {
            if let Some(out_f32) = (out as &mut dyn Any).downcast_mut::<Vec<f32>>() {
                for chunk in raw.chunks_exact(4) {
                    out_f32.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
                }
            } else if let Some(out_f16) = (out as &mut dyn Any).downcast_mut::<Vec<F16>>() {
                let mut f32_buf = [0.0_f32; 1024];
                let mut dst_buf = [F16::ZERO; 1024];
                let mut chunks = raw.chunks_exact(4);
                loop {
                    let mut count = 0;
                    for slot in &mut f32_buf {
                        let Some(chunk) = chunks.next() else {
                            break;
                        };
                        *slot = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                        count += 1;
                    }
                    if count == 0 {
                        break;
                    }
                    F16::narrow_slice(&f32_buf[..count], &mut dst_buf[..count]);
                    out_f16.extend_from_slice(&dst_buf[..count]);
                }
            } else {
                for chunk in raw.chunks_exact(4) {
                    let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                    out.push(<T as FloatElement>::from_f64(f64::from(v)));
                }
            }
        }
        "F64" => {
            for chunk in raw.chunks_exact(8) {
                let v = f64::from_le_bytes([
                    chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
                ]);
                out.push(<T as FloatElement>::from_f64(v));
            }
        }
        "F16" => {
            if let Some(out_f16) = (out as &mut dyn Any).downcast_mut::<Vec<F16>>() {
                for chunk in raw.chunks_exact(2) {
                    out_f16.push(F16(u16::from_le_bytes([chunk[0], chunk[1]])));
                }
            } else {
                for chunk in raw.chunks_exact(2) {
                    let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                    let v = F16(bits).to_f64();
                    out.push(<T as FloatElement>::from_f64(v));
                }
            }
        }
        "BF16" => {
            // Note: BF16 has a wider exponent range than F16; values with
            // |w| > 65504.0 saturate/overflow to ±inf when converting to F16.
            if let Some(out_f16) = (out as &mut dyn Any).downcast_mut::<Vec<F16>>() {
                let lut = bf16_to_f16_lut();
                for chunk in raw.chunks_exact(2) {
                    let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                    out_f16.push(F16(lut[usize::from(bits)]));
                }
            } else if let Some(out_f32) = (out as &mut dyn Any).downcast_mut::<Vec<f32>>() {
                for chunk in raw.chunks_exact(2) {
                    let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                    out_f32.push(f32::from_bits(u32::from(bits) << 16));
                }
            } else {
                for chunk in raw.chunks_exact(2) {
                    let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                    let v = Bf16(bits).to_f64();
                    out.push(<T as FloatElement>::from_f64(v));
                }
            }
        }
        other => return Err(SafetensorsError::UnsupportedDtype(other.to_owned())),
    }
    Ok(())
}

fn float_dtype_tag_and_width<T: Float + FloatElement + 'static>(
) -> Result<(&'static str, usize), SafetensorsError> {
    if TypeId::of::<T>() == TypeId::of::<f64>() {
        Ok(("F64", 8))
    } else if TypeId::of::<T>() == TypeId::of::<f32>() {
        Ok(("F32", 4))
    } else if TypeId::of::<T>() == TypeId::of::<F16>() {
        Ok(("F16", 2))
    } else if TypeId::of::<T>() == TypeId::of::<Bf16>() {
        Ok(("BF16", 2))
    } else {
        Err(SafetensorsError::UnsupportedDtype(
            std::any::type_name::<T>().to_owned(),
        ))
    }
}

/// Cast `&[T]` to `&[U]` only when `T` and `U` are the exact same concrete
/// `'static` type.
#[inline]
fn try_cast_exact_slice<T: 'static, U: 'static>(values: &[T]) -> Option<&[U]> {
    if TypeId::of::<T>() == TypeId::of::<U>() {
        // SAFETY: `TypeId::of::<T>() == TypeId::of::<U>()` guarantees identical
        // concrete type, alignment, layout, and validity invariants.
        Some(unsafe { std::slice::from_raw_parts(values.as_ptr().cast::<U>(), values.len()) })
    } else {
        None
    }
}

fn encode_float_to_bytes_into<T: Float + FloatElement + 'static>(
    values: &[T],
    out: &mut Vec<u8>,
) -> Result<(), SafetensorsError> {
    out.clear();
    if let Some(slice) = try_cast_exact_slice::<T, f64>(values) {
        out.reserve(slice.len() * 8);
        for &f in slice {
            out.extend_from_slice(&f.to_le_bytes());
        }
        Ok(())
    } else if let Some(slice) = try_cast_exact_slice::<T, f32>(values) {
        out.reserve(slice.len() * 4);
        for &f in slice {
            out.extend_from_slice(&f.to_le_bytes());
        }
        Ok(())
    } else if let Some(slice) = try_cast_exact_slice::<T, F16>(values) {
        out.reserve(slice.len() * 2);
        for &h in slice {
            out.extend_from_slice(&h.0.to_le_bytes());
        }
        Ok(())
    } else if let Some(slice) = try_cast_exact_slice::<T, Bf16>(values) {
        out.reserve(slice.len() * 2);
        for &h in slice {
            out.extend_from_slice(&h.0.to_le_bytes());
        }
        Ok(())
    } else {
        Err(SafetensorsError::UnsupportedDtype(
            std::any::type_name::<T>().to_owned(),
        ))
    }
}

/// Load a single `.safetensors` file into a [`StateDict`], converting floating
/// dtypes (`F32`, `F64`, `F16`, `BF16`) into `T`.
///
/// # Errors
///
/// Returns [`SafetensorsError`] on I/O, JSON, bounds, dtype, or backend failure.
pub fn load_safetensors<T, B>(
    path: &Path,
    limits: StateLimits,
) -> Result<StateDict<T, B>, SafetensorsError>
where
    T: Float + FloatElement,
    B: ComputeBackend + Default,
{
    let mut file = File::open(path)?;
    let header = validate_and_parse_header(&mut file, limits)?;
    let data_base = 8u64 + header.header_len;
    let backend = B::default();
    let mut state = StateDict::new();

    // Read tensors in ascending byte-offset order so I/O stays sequential,
    // reusing scratch buffers across tensors.
    let mut ordered: Vec<(String, SafetensorsEntry)> = header.tensors.into_iter().collect();
    ordered.sort_unstable_by_key(|(_, entry)| entry.data_offsets[0]);

    let mut raw: Vec<u8> = Vec::new();
    let mut values: Vec<T> = Vec::new();
    let mut cursor = data_base;

    for (name, entry) in ordered {
        if !is_supported_float_dtype(&entry.dtype) {
            return Err(SafetensorsError::UnsupportedDtype(entry.dtype));
        }
        let [start, end] = entry.data_offsets;
        let byte_len = end - start;
        let numel: usize = entry.shape.iter().product();
        let target = data_base + start as u64;
        if cursor != target {
            file.seek(SeekFrom::Start(target))?;
        }
        raw.resize(byte_len, 0);
        file.read_exact(&mut raw)?;
        cursor = target + byte_len as u64;
        decode_bytes_to_float_into::<T>(&entry.dtype, &raw, numel, &mut values)?;
        let tensor = Tensor::from_slice_on(entry.shape, &values, &backend)
            .map_err(|e| SafetensorsError::Backend(e.to_string()))?;
        state.insert(name, tensor);
    }

    Ok(state)
}

/// Load a single or HuggingFace sharded `safetensors` checkpoint.
///
/// `path` may be:
/// - a single `.safetensors` file,
/// - a `model.safetensors.index.json` file, or
/// - a directory containing either `model.safetensors.index.json` or `model.safetensors`.
///
/// # Errors
///
/// Returns [`SafetensorsError`] if no checkpoint is found, any shard fails
/// validation, or duplicate tensor names appear across shards.
pub fn load_safetensors_sharded<T, B>(
    path: &Path,
    limits: StateLimits,
) -> Result<StateDict<T, B>, SafetensorsError>
where
    T: Float + FloatElement,
    B: ComputeBackend + Default,
{
    let resolved = if path.is_dir() {
        let index = path.join("model.safetensors.index.json");
        if index.exists() {
            index
        } else {
            path.join("model.safetensors")
        }
    } else {
        path.to_path_buf()
    };

    if resolved
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("json"))
    {
        let base_dir = resolved.parent().unwrap_or_else(|| Path::new("."));
        let canon_base = std::fs::canonicalize(base_dir)?;
        let index_file = File::open(&resolved)?;
        let mut index_bytes = Vec::new();
        index_file
            .take(MAX_HEADER_BYTES.saturating_add(1))
            .read_to_end(&mut index_bytes)?;
        if index_bytes.len() as u64 > MAX_HEADER_BYTES {
            return Err(SafetensorsError::InvalidFormat(format!(
                "shard index exceeds {MAX_HEADER_BYTES} byte limit"
            )));
        }
        let index: ShardIndexFile = serde_json::from_slice(&index_bytes)?;
        let mut shards: Vec<String> = index
            .weight_map
            .values()
            .cloned()
            .collect::<HashSet<_>>()
            .into_iter()
            .collect();
        shards.sort();

        let mut merged = StateDict::new();
        let mut total_bytes = 0usize;
        for shard_name in shards {
            if !validate_shard_rel_path(&shard_name) {
                return Err(SafetensorsError::InvalidFormat(format!(
                    "unsafe shard path '{shard_name}'"
                )));
            }
            let shard_path = base_dir.join(&shard_name);
            let canon_shard = std::fs::canonicalize(&shard_path)?;
            if !canon_shard.starts_with(&canon_base) {
                return Err(SafetensorsError::InvalidFormat(format!(
                    "shard path '{shard_name}' escapes checkpoint directory"
                )));
            }
            let shard_state = load_safetensors::<T, B>(&canon_shard, limits)?;
            for (name, tensor) in shard_state.tensors {
                if merged.get(&name).is_some() {
                    return Err(SafetensorsError::InvalidFormat(format!(
                        "duplicate tensor '{name}' across shards"
                    )));
                }
                match index.weight_map.get(&name) {
                    Some(declared) => {
                        if declared != &shard_name {
                            return Err(SafetensorsError::InvalidFormat(format!(
                                "tensor '{name}' found in '{shard_name}', expected '{declared}'"
                            )));
                        }
                    }
                    None => {
                        return Err(SafetensorsError::InvalidFormat(format!(
                            "shard '{shard_name}' contains undeclared tensor '{name}' not listed in index weight_map"
                        )));
                    }
                }
                let tensor_bytes = tensor
                    .numel()
                    .checked_mul(std::mem::size_of::<T>())
                    .ok_or_else(|| {
                        SafetensorsError::InvalidFormat(format!(
                            "tensor '{name}' byte count overflows usize"
                        ))
                    })?;
                total_bytes = total_bytes.checked_add(tensor_bytes).ok_or_else(|| {
                    SafetensorsError::InvalidFormat(
                        "aggregate sharded tensor bytes overflow usize".to_owned(),
                    )
                })?;
                if total_bytes > limits.total_tensor_bytes {
                    return Err(SafetensorsError::InvalidFormat(format!(
                        "aggregate sharded bytes {total_bytes} exceed limit {}",
                        limits.total_tensor_bytes
                    )));
                }
                merged.insert(name, tensor);
                if merged.len() > limits.tensors {
                    return Err(SafetensorsError::InvalidFormat(format!(
                        "aggregate sharded tensor count {} exceeds limit {}",
                        merged.len(),
                        limits.tensors
                    )));
                }
            }
        }
        for (name, shard_name) in &index.weight_map {
            if merged.get(name).is_none() {
                return Err(SafetensorsError::InvalidFormat(format!(
                    "index declares tensor '{name}' in '{shard_name}', but it was not found"
                )));
            }
        }
        Ok(merged)
    } else {
        load_safetensors::<T, B>(&resolved, limits)
    }
}

/// Write a [`StateDict`] to a deterministic `.safetensors` file.
///
/// # Errors
///
/// Returns [`SafetensorsError`] on backend host copy, JSON serialization, or
/// filesystem write failure.
pub fn save_safetensors<T, B>(
    state: &StateDict<T, B>,
    path: &Path,
    metadata: Option<BTreeMap<String, String>>,
) -> Result<(), SafetensorsError>
where
    T: Float + FloatElement + 'static,
    B: ComputeBackend + Default,
{
    let backend = B::default();
    let (dtype_str, dtype_width) = float_dtype_tag_and_width::<T>()?;
    let mut names: Vec<&String> = state.tensors.keys().collect();
    names.sort_unstable();

    // Pass 1: build the deterministic JSON header and byte offsets without
    // materializing the full model payload in host memory.
    let mut header_map = serde_json::Map::new();
    if let Some(meta) = metadata {
        header_map.insert("__metadata__".to_owned(), serde_json::to_value(meta)?);
    }

    let mut offset = 0usize;
    for name in &names {
        if name.is_empty() || name.as_str() == "__metadata__" {
            return Err(SafetensorsError::InvalidFormat(format!(
                "invalid tensor name '{name}'"
            )));
        }
        let tensor = state
            .tensors
            .get(*name)
            .ok_or_else(|| SafetensorsError::InvalidFormat(format!("missing key '{name}'")))?;
        let byte_len = tensor.numel().checked_mul(dtype_width).ok_or_else(|| {
            SafetensorsError::InvalidFormat(format!("tensor '{name}' byte size overflows usize"))
        })?;
        let start = offset;
        let end = start.checked_add(byte_len).ok_or_else(|| {
            SafetensorsError::InvalidFormat("archive data offset overflows usize".to_owned())
        })?;
        offset = end;

        let entry_json = serde_json::json!({
            "dtype": dtype_str,
            "shape": tensor.shape(),
            "data_offsets": [start, end],
        });
        header_map.insert((*name).clone(), entry_json);
    }

    let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header_map))?;
    let header_len = u64::try_from(header_bytes.len())
        .map_err(|_| SafetensorsError::InvalidFormat("header length overflows u64".to_owned()))?;
    if header_len > MAX_HEADER_BYTES {
        return Err(SafetensorsError::InvalidFormat(format!(
            "serialized header length {header_len} exceeds limit {MAX_HEADER_BYTES}"
        )));
    }

    // Pass 2: stream each tensor through reusable host/byte scratch buffers.
    static SAVE_NONCE: AtomicU64 = AtomicU64::new(0);
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let tmp_name = format!(
        ".{}.tmp-{}-{}",
        path.file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("safetensors"),
        std::process::id(),
        SAVE_NONCE.fetch_add(1, Ordering::Relaxed)
    );
    let tmp_path = match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.join(tmp_name),
        _ => Path::new(&tmp_name).to_path_buf(),
    };
    let write_res = (|| -> Result<(), SafetensorsError> {
        let file = File::create(&tmp_path)?;
        let mut writer = BufWriter::new(file);
        writer.write_all(&header_len.to_le_bytes())?;
        writer.write_all(&header_bytes)?;

        let mut host_scratch: Vec<T> = Vec::new();
        let mut raw_scratch: Vec<u8> = Vec::new();

        for name in &names {
            let tensor = state
                .tensors
                .get(*name)
                .ok_or_else(|| SafetensorsError::InvalidFormat(format!("missing key '{name}'")))?;
            let values_slice: &[T] = if let Some(slice) = tensor.storage().try_as_slice() {
                if tensor.is_contiguous() {
                    let off = tensor.layout().offset();
                    &slice[off..off + tensor.numel()]
                } else {
                    host_scratch = tensor
                        .to_vec_on(&backend)
                        .map_err(|e| SafetensorsError::Backend(e.to_string()))?;
                    &host_scratch
                }
            } else if tensor.is_contiguous()
                && tensor.layout().offset() == 0
                && tensor.storage().len() == tensor.numel()
            {
                host_scratch.resize(tensor.numel(), T::ZERO);
                backend
                    .copy_to_host(tensor.storage(), &mut host_scratch)
                    .map_err(|e| SafetensorsError::Backend(e.to_string()))?;
                &host_scratch
            } else {
                // Narrowed/offset/non-contiguous device views must be compacted
                // because `copy_to_host` reads the entire backing storage.
                host_scratch = tensor
                    .to_vec_on(&backend)
                    .map_err(|e| SafetensorsError::Backend(e.to_string()))?;
                &host_scratch
            };
            encode_float_to_bytes_into(values_slice, &mut raw_scratch)?;
            writer.write_all(&raw_scratch)?;
        }

        writer.flush()?;
        let file = writer
            .into_inner()
            .map_err(std::io::IntoInnerError::into_error)?;
        file.sync_all()?;
        Ok(())
    })();
    if let Err(err) = write_res {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(err);
    }
    if let Err(err) = std::fs::rename(&tmp_path, path) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(err.into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #![expect(
        clippy::unwrap_used,
        reason = "test assertions surface failures immediately by design"
    )]
    use super::*;
    use coeus_core::MoiraiBackend;

    fn temp_path(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "coeus_safetensors_test_{}_{}",
            std::process::id(),
            name
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn roundtrip_f32_and_f16_and_bf16() {
        let dir = temp_path("roundtrip");
        let path_f32 = dir.join("model_f32.safetensors");
        let mut state = StateDict::<f32, MoiraiBackend>::new();
        state.insert(
            "w",
            Tensor::from_slice([2, 3], &[1.0_f32, -2.5, 0.25, 3.0, -0.5, 4.0]).unwrap(),
        );
        let mut meta = BTreeMap::new();
        meta.insert("format".to_owned(), "pt".to_owned());
        save_safetensors(&state, &path_f32, Some(meta)).unwrap();

        let header = inspect_safetensors(&path_f32, StateLimits::default()).unwrap();
        assert_eq!(
            header.metadata.get("format").map(String::as_str),
            Some("pt")
        );
        assert_eq!(header.tensors["w"].dtype, "F32");

        let loaded =
            load_safetensors::<f32, MoiraiBackend>(&path_f32, StateLimits::default()).unwrap();
        assert_eq!(
            loaded.get("w").unwrap().as_slice(),
            &[1.0_f32, -2.5, 0.25, 3.0, -0.5, 4.0]
        );

        // Write BF16 and F16 directly and load as f32.
        let path_bf16 = dir.join("model_bf16.safetensors");
        let mut bf_state = StateDict::<Bf16, MoiraiBackend>::new();
        bf_state.insert(
            "w",
            Tensor::from_slice(
                [4],
                &[
                    Bf16::from_f64(1.0),
                    Bf16::from_f64(-2.0),
                    Bf16::from_f64(0.5),
                    Bf16::from_f64(3.25),
                ],
            )
            .unwrap(),
        );
        save_safetensors(&bf_state, &path_bf16, None).unwrap();
        let bf_loaded =
            load_safetensors::<f32, MoiraiBackend>(&path_bf16, StateLimits::default()).unwrap();
        assert_eq!(
            bf_loaded.get("w").unwrap().as_slice(),
            &[1.0, -2.0, 0.5, 3.25]
        );

        let path_f16 = dir.join("model_f16.safetensors");
        let mut f16_state = StateDict::<F16, MoiraiBackend>::new();
        f16_state.insert(
            "w",
            Tensor::from_slice([2], &[F16::from_f64(1.5), F16::from_f64(-0.25)]).unwrap(),
        );
        save_safetensors(&f16_state, &path_f16, None).unwrap();
        let f16_loaded =
            load_safetensors::<f32, MoiraiBackend>(&path_f16, StateLimits::default()).unwrap();
        assert_eq!(f16_loaded.get("w").unwrap().as_slice(), &[1.5, -0.25]);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn loads_sharded_index_and_rejects_bad_offsets() {
        let dir = temp_path("sharded");
        let mut s1 = StateDict::<f32, MoiraiBackend>::new();
        s1.insert("a", Tensor::from_slice([2], &[1.0_f32, 2.0]).unwrap());
        save_safetensors(&s1, &dir.join("model-00001-of-00002.safetensors"), None).unwrap();

        let mut s2 = StateDict::<f32, MoiraiBackend>::new();
        s2.insert("b", Tensor::from_slice([2], &[3.0_f32, 4.0]).unwrap());
        save_safetensors(&s2, &dir.join("model-00002-of-00002.safetensors"), None).unwrap();

        let index = serde_json::json!({
            "weight_map": {
                "a": "model-00001-of-00002.safetensors",
                "b": "model-00002-of-00002.safetensors"
            }
        });
        std::fs::write(
            dir.join("model.safetensors.index.json"),
            serde_json::to_vec(&index).unwrap(),
        )
        .unwrap();

        let merged =
            load_safetensors_sharded::<f32, MoiraiBackend>(&dir, StateLimits::default()).unwrap();
        assert_eq!(merged.get("a").unwrap().as_slice(), &[1.0, 2.0]);
        assert_eq!(merged.get("b").unwrap().as_slice(), &[3.0, 4.0]);

        // Malformed offset test.
        let bad = dir.join("bad.safetensors");
        let hdr = br#"{"x":{"dtype":"F32","shape":[2],"data_offsets":[0,999]}}"#;
        let mut buf = (hdr.len() as u64).to_le_bytes().to_vec();
        buf.extend_from_slice(hdr);
        buf.extend_from_slice(&[0u8; 8]);
        std::fs::write(&bad, &buf).unwrap();
        assert!(load_safetensors::<f32, MoiraiBackend>(&bad, StateLimits::default()).is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn rejects_duplicate_keys_overlapping_offsets_and_traversal() {
        let dir = temp_path("security");

        // Duplicate JSON keys.
        let dup = dir.join("dup.safetensors");
        let hdr_dup = br#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
        let mut buf = (hdr_dup.len() as u64).to_le_bytes().to_vec();
        buf.extend_from_slice(hdr_dup);
        buf.extend_from_slice(&[0u8; 4]);
        std::fs::write(&dup, &buf).unwrap();
        assert!(load_safetensors::<f32, MoiraiBackend>(&dup, StateLimits::default()).is_err());

        // Overlapping data_offsets.
        let ovl = dir.join("ovl.safetensors");
        let hdr_ovl = br#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"b":{"dtype":"F32","shape":[2],"data_offsets":[4,12]}}"#;
        let mut buf2 = (hdr_ovl.len() as u64).to_le_bytes().to_vec();
        buf2.extend_from_slice(hdr_ovl);
        buf2.extend_from_slice(&[0u8; 12]);
        std::fs::write(&ovl, &buf2).unwrap();
        assert!(load_safetensors::<f32, MoiraiBackend>(&ovl, StateLimits::default()).is_err());

        // Unsupported dtype rejected before reading huge payload.
        let int_file = dir.join("int.safetensors");
        let hdr_int = br#"{"q":{"dtype":"I32","shape":[1],"data_offsets":[0,4]}}"#;
        let mut buf3 = (hdr_int.len() as u64).to_le_bytes().to_vec();
        buf3.extend_from_slice(hdr_int);
        buf3.extend_from_slice(&[0u8; 4]);
        std::fs::write(&int_file, &buf3).unwrap();
        assert!(matches!(
            load_safetensors::<f32, MoiraiBackend>(&int_file, StateLimits::default()),
            Err(SafetensorsError::UnsupportedDtype(_))
        ));

        // Legitimate double-dot filename allowed by validator, traversal blocked.
        assert!(validate_shard_rel_path("model..v2.safetensors"));
        assert!(!validate_shard_rel_path("../escape.safetensors"));
        assert!(!validate_shard_rel_path("/etc/passwd"));
        assert!(!validate_shard_rel_path("sub\\shard.safetensors"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn rejects_duplicate_weight_map_keys_and_undeclared_shard_tensor() {
        let dir = temp_path("shard_strict");
        let mut s1 = StateDict::<f32, MoiraiBackend>::new();
        s1.insert("a", Tensor::from_slice([2], &[1.0_f32, 2.0]).unwrap());
        s1.insert("extra", Tensor::from_slice([1], &[9.0_f32]).unwrap());
        save_safetensors(&s1, &dir.join("model-00001-of-00001.safetensors"), None).unwrap();

        // Duplicate key in weight_map must be rejected.
        let dup_idx = br#"{"weight_map":{"a":"model-00001-of-00001.safetensors","a":"model-00001-of-00001.safetensors"}}"#;
        std::fs::write(dir.join("model.safetensors.index.json"), dup_idx).unwrap();
        let err = match load_safetensors_sharded::<f32, MoiraiBackend>(&dir, StateLimits::default())
        {
            Err(err) => err,
            Ok(_) => panic!("expected duplicate weight_map key error"),
        };
        assert!(
            err.to_string().contains("duplicate weight_map key"),
            "unexpected error: {err}"
        );

        // Undeclared extra tensor in shard must be rejected.
        let missing_idx = br#"{"weight_map":{"a":"model-00001-of-00001.safetensors"}}"#;
        std::fs::write(dir.join("model.safetensors.index.json"), missing_idx).unwrap();
        let err2 =
            match load_safetensors_sharded::<f32, MoiraiBackend>(&dir, StateLimits::default()) {
                Err(err) => err,
                Ok(_) => panic!("expected undeclared shard tensor error"),
            };
        assert!(
            err2.to_string().contains("undeclared tensor"),
            "unexpected error: {err2}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn bf16_to_f16_lut_and_bf16_to_f32_are_bit_exact_for_all_65536_values() {
        let mut raw = Vec::with_capacity(65_536 * 2);
        for bits in 0u32..65_536 {
            raw.extend_from_slice(&(bits as u16).to_le_bytes());
        }

        // Verify BF16 -> F16 LUT matches Bf16(bits).to_f64() -> F16::from_f64 bit-for-bit.
        let mut got_f16: Vec<F16> = Vec::new();
        decode_bytes_to_float_into::<F16>("BF16", &raw, 65_536, &mut got_f16).unwrap();
        assert_eq!(got_f16.len(), 65_536);
        for (bits, got) in got_f16.iter().enumerate() {
            let expected = F16::from_f64(Bf16(bits as u16).to_f64());
            assert_eq!(
                got.0, expected.0,
                "BF16->F16 bit mismatch for bits=0x{bits:04x}: got=0x{:04x}, expected=0x{:04x}",
                got.0, expected.0
            );
        }

        // Verify BF16 -> f32 shift path matches Bf16(bits).to_f64() as f32 bit-for-bit
        // (for non-NaN bit patterns and preserving NaN-ness on all NaN patterns).
        let mut got_f32: Vec<f32> = Vec::new();
        decode_bytes_to_float_into::<f32>("BF16", &raw, 65_536, &mut got_f32).unwrap();
        assert_eq!(got_f32.len(), 65_536);
        for (bits, &got) in got_f32.iter().enumerate() {
            let expected = Bf16(bits as u16).to_f64() as f32;
            if expected.is_nan() {
                assert!(
                    got.is_nan(),
                    "BF16->f32 NaN lost for bits=0x{bits:04x}: got={got}"
                );
            } else {
                assert_eq!(
                    got.to_bits(),
                    expected.to_bits(),
                    "BF16->f32 bit mismatch for bits=0x{bits:04x}: got=0x{:08x}, expected=0x{:08x}",
                    got.to_bits(),
                    expected.to_bits()
                );
            }
        }
    }

    #[test]
    fn direct_le_encode_round_trips_f16_and_bf16_bit_exact() {
        let f16_vals: Vec<F16> = [
            0x0000_u16, 0x8000, 0x0001, 0x3c00, 0xbc00, 0x7bff, 0xfbff, 0x7c00, 0xfc00, 0x7e00,
        ]
        .into_iter()
        .map(F16)
        .collect();
        let mut raw_f16 = Vec::new();
        encode_float_to_bytes_into(&f16_vals, &mut raw_f16).unwrap();
        let mut dec_f16 = Vec::new();
        decode_bytes_to_float_into::<F16>("F16", &raw_f16, f16_vals.len(), &mut dec_f16).unwrap();
        for (a, b) in f16_vals.iter().zip(dec_f16.iter()) {
            assert_eq!(a.0, b.0);
        }

        let bf16_vals: Vec<Bf16> = [
            0x0000_u16, 0x8000, 0x0001, 0x3f80, 0xbf80, 0x7f7f, 0xff7f, 0x7f80, 0xff80, 0x7fc1,
        ]
        .into_iter()
        .map(Bf16)
        .collect();
        let mut raw_bf16 = Vec::new();
        encode_float_to_bytes_into(&bf16_vals, &mut raw_bf16).unwrap();
        for (val, chunk) in bf16_vals.iter().zip(raw_bf16.chunks_exact(2)) {
            assert_eq!(u16::from_le_bytes([chunk[0], chunk[1]]), val.0);
        }
    }
}
