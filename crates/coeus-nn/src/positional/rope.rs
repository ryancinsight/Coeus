// ── Rotary Positional Embedding (RoPE) ──
//
// Applies a rotation to the input tensor (assumed shape [batch, seq_len, num_heads, d_head])
// using precomputed cos and sin tables.
//
// x_rotated = x * cos + rotate_half(x) * sin
//
// where rotate_half([x1, x2]) = [-x2, x1].

use crate::module::{Module, ModuleError};
use coeus_autograd::Var;
use coeus_core::{Float, FloatElement, MoiraiBackend, Scalar, Storage};
use coeus_tensor::Tensor;

/// Frequency scaling configuration for Rotary Positional Embeddings (RoPE).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum RopeScaling {
    /// Standard unscaled RoPE frequencies.
    #[default]
    None,
    /// Linear position interpolation (`pos / factor`).
    Linear {
        /// Context extension scale factor (`>= 1.0`).
        factor: f64,
    },
    /// NTK-aware base scaling (`base * factor^(d / (d - 2))`).
    NtkAware {
        /// Context extension scale factor (`>= 1.0`).
        factor: f64,
    },
    /// YaRN (Yet another RoPE extensioN) frequency ramp + attention temperature scaling.
    Yarn {
        /// Context extension scale factor (`>= 1.0`).
        factor: f64,
        /// Original pretrained context window length.
        original_max_position_embeddings: usize,
        /// High-frequency boundary rotation count.
        beta_fast: f64,
        /// Low-frequency boundary rotation count.
        beta_slow: f64,
    },
    /// Meta Llama-3.1/3.2 smooth wavelength interpolation scaling.
    Llama3 {
        /// Context extension scale factor (`>= 1.0`).
        factor: f64,
        /// Low-frequency wavelength divisor (`> 0.0`).
        low_freq_factor: f64,
        /// High-frequency wavelength divisor (`> low_freq_factor`).
        high_freq_factor: f64,
        /// Original pretrained context window length (`>= 1`).
        original_max_position_embeddings: usize,
    },
    /// Dual Chunk Attention combined with YaRN frequency scaling for
    /// 1M-token context windows with bounded relative rotary positions.
    DualChunkYarn {
        /// Context extension scale factor (`>= 1.0`).
        factor: f64,
        /// Original pretrained context window length (`>= 1`).
        original_max_position_embeddings: usize,
        /// High-frequency boundary rotation count (`> beta_slow`).
        beta_fast: f64,
        /// Low-frequency boundary rotation count (`> 0.0`).
        beta_slow: f64,
        /// Intra-chunk span size (`>= 1`).
        chunk_size: usize,
        /// Local continuity window size (`>= 1`).
        local_window: usize,
    },
}

/// Rotary Positional Embedding (RoPE) layer.
///
/// Precomputes `cos` and `sin` tables of shape `[cached_len, d_head]` where
/// `cached_len = max_len.min(table_cap.max(1))`, and applies them to query/key
/// tensors of shape `[batch, seq_len, num_heads, d_head]`. Positions beyond
/// `cached_len` (up to `max_len`) are evaluated on demand in `f64` from
/// `inv_freqs` for drift-free long-context support without gigabyte table allocations.
#[derive(Clone)]
pub struct RotaryEmbedding<T: Scalar, B: coeus_ops::BackendOps<T> + Default = MoiraiBackend> {
    /// Precomputed cos table: `[cached_len, d_head]`.
    pub cos: Tensor<T, B>,
    /// Precomputed sin table: `[cached_len, d_head]`.
    pub sin: Tensor<T, B>,
    /// Precomputed half-width cos table: `[cached_len, d_head / 2]` for fused RoPE kernels.
    pub cos_half: Tensor<T, B>,
    /// Precomputed half-width sin table: `[cached_len, d_head / 2]` for fused RoPE kernels.
    pub sin_half: Tensor<T, B>,
    /// Scaled inverse frequencies (`len == d_head / 2`) retained in `f64` for exact on-demand trig.
    inv_freqs: Vec<f64>,
    /// Linear position scaling multiplier (`1.0 / factor` for [`RopeScaling::Linear`], `1.0` otherwise).
    pos_scale: f64,
    /// Attention temperature multiplier (`0.1 * ln(factor) + 1.0` for YaRN variants, `1.0` otherwise).
    mscale: f64,
    /// Maximum number of positions cached in device `cos`/`sin` tables.
    table_cap: usize,
    /// Maximum sequence length supported (including on-demand evaluation beyond `table_cap`).
    pub max_len: usize,
    /// Dimension per attention head (must be even).
    pub d_head: usize,
    /// Scaling strategy used to construct the tables.
    pub scaling: RopeScaling,
}

type CosSinPair<T, B> = (Tensor<T, B>, Tensor<T, B>);

impl<T: Float + FloatElement, B: coeus_ops::BackendOps<T> + Default> RotaryEmbedding<T, B> {
    /// Create a new unscaled Rotary Embedding layer.
    ///
    /// - `max_len`: maximum sequence length.
    /// - `d_head`: dimension per attention head (must be even).
    /// - `base`: base value for theta (typically 10000.0 or 1000000.0 for Qwen3).
    pub fn new(
        max_len: usize,
        d_head: usize,
        base: f64,
    ) -> Result<Self, crate::init::InitializationError<B::Error>> {
        Self::with_scaling(max_len, d_head, base, RopeScaling::None)
    }

    /// Create a Rotary Embedding layer with an explicit [`RopeScaling`] strategy.
    ///
    /// Precomputes tables up to `max_len`. For 1M-token contexts, prefer
    /// [`Self::with_scaling_capped`] to bound device table memory.
    ///
    /// # Errors
    ///
    /// Returns [`crate::init::InitializationError`] if backend table upload fails.
    pub fn with_scaling(
        max_len: usize,
        d_head: usize,
        base: f64,
        scaling: RopeScaling,
    ) -> Result<Self, crate::init::InitializationError<B::Error>> {
        Self::with_scaling_capped(max_len, max_len, d_head, base, scaling)
    }

    /// Create a Rotary Embedding layer with an explicit [`RopeScaling`] strategy
    /// and a cap on the precomputed table length (`cached_len = max_len.min(table_cap.max(1))`).
    ///
    /// Positions in `[cached_len, max_len)` are evaluated on demand in `f64` from
    /// the stored inverse frequencies, enabling e.g. `max_len = 1_048_576` with
    /// `table_cap = 4096` in ~6 MiB of device memory instead of ~1.5 GiB.
    ///
    /// # Errors
    ///
    /// Returns [`crate::init::InitializationError`] if parameters are invalid or
    /// backend table upload fails.
    #[allow(clippy::too_many_lines)]
    pub fn with_scaling_capped(
        max_len: usize,
        table_cap: usize,
        d_head: usize,
        base: f64,
        scaling: RopeScaling,
    ) -> Result<Self, crate::init::InitializationError<B::Error>> {
        if d_head < 2 || !d_head.is_multiple_of(2) {
            return Err(crate::init::InitializationError::InvalidFan {
                parameter: "rope_d_head",
                value: d_head,
            });
        }
        if !base.is_finite() || base <= 0.0 {
            return Err(crate::init::InitializationError::NonFiniteParameter {
                parameter: "rope_base",
                value: base,
            });
        }
        let backend = B::default();
        let half_dim = d_head / 2;
        let effective_cap = table_cap.max(1);
        let cached_len = max_len.min(effective_cap);

        let (effective_base, pos_scale, mscale, yarn_params, llama3_params) = match scaling {
            RopeScaling::None => (base, 1.0, 1.0, None, None),
            RopeScaling::Linear { factor } => {
                if !factor.is_finite() || factor < 1.0 {
                    return Err(crate::init::InitializationError::NonFiniteParameter {
                        parameter: "rope_linear_factor",
                        value: factor,
                    });
                }
                (base, 1.0 / factor, 1.0, None, None)
            }
            RopeScaling::NtkAware { factor } => {
                if !factor.is_finite() || factor < 1.0 {
                    return Err(crate::init::InitializationError::NonFiniteParameter {
                        parameter: "rope_ntk_factor",
                        value: factor,
                    });
                }
                let d = <f64 as FloatElement>::from_count(d_head);
                let exp = if d_head > 2 { d / (d - 2.0) } else { 1.0 };
                (base * factor.powf(exp), 1.0, 1.0, None, None)
            }
            RopeScaling::Yarn {
                factor,
                original_max_position_embeddings,
                beta_fast,
                beta_slow,
            } => {
                validate_yarn_params(
                    base,
                    factor,
                    original_max_position_embeddings,
                    beta_fast,
                    beta_slow,
                )?;
                let m = 0.1 * factor.ln() + 1.0;
                (
                    base,
                    1.0,
                    m,
                    Some((
                        factor,
                        original_max_position_embeddings,
                        beta_fast,
                        beta_slow,
                    )),
                    None,
                )
            }
            RopeScaling::DualChunkYarn {
                factor,
                original_max_position_embeddings,
                beta_fast,
                beta_slow,
                chunk_size,
                local_window,
            } => {
                validate_yarn_params(
                    base,
                    factor,
                    original_max_position_embeddings,
                    beta_fast,
                    beta_slow,
                )?;
                if chunk_size == 0 {
                    return Err(crate::init::InitializationError::InvalidFan {
                        parameter: "rope_dca_chunk_size",
                        value: 0,
                    });
                }
                if local_window == 0 {
                    return Err(crate::init::InitializationError::InvalidFan {
                        parameter: "rope_dca_local_window",
                        value: 0,
                    });
                }
                let m = 0.1 * factor.ln() + 1.0;
                (
                    base,
                    1.0,
                    m,
                    Some((
                        factor,
                        original_max_position_embeddings,
                        beta_fast,
                        beta_slow,
                    )),
                    None,
                )
            }
            RopeScaling::Llama3 {
                factor,
                low_freq_factor,
                high_freq_factor,
                original_max_position_embeddings,
            } => {
                if !factor.is_finite() || factor < 1.0 {
                    return Err(crate::init::InitializationError::NonFiniteParameter {
                        parameter: "rope_llama3_factor",
                        value: factor,
                    });
                }
                if !low_freq_factor.is_finite() || low_freq_factor <= 0.0 {
                    return Err(crate::init::InitializationError::NonFiniteParameter {
                        parameter: "rope_llama3_low_freq_factor",
                        value: low_freq_factor,
                    });
                }
                if !high_freq_factor.is_finite() || high_freq_factor <= low_freq_factor {
                    return Err(crate::init::InitializationError::NonFiniteParameter {
                        parameter: "rope_llama3_high_freq_factor",
                        value: high_freq_factor,
                    });
                }
                if original_max_position_embeddings == 0 {
                    return Err(crate::init::InitializationError::InvalidFan {
                        parameter: "rope_llama3_original_max_position_embeddings",
                        value: 0,
                    });
                }
                (
                    base,
                    1.0,
                    1.0,
                    None,
                    Some((
                        factor,
                        low_freq_factor,
                        high_freq_factor,
                        original_max_position_embeddings,
                    )),
                )
            }
        };

        let mut inv_freqs = Vec::with_capacity(half_dim);
        let d_f64 = <f64 as FloatElement>::from_count(d_head);

        for i in 0..half_dim {
            let i_f64 = <f64 as FloatElement>::from_count(i);
            let inv_freq = effective_base.powf(-2.0 * i_f64 / d_f64);
            let freq = if let Some((factor, orig_max, beta_fast, beta_slow)) = yarn_params {
                let orig_f = <f64 as FloatElement>::from_count(orig_max);
                let low = (d_f64 * (orig_f / (beta_fast * 2.0 * std::f64::consts::PI)).ln())
                    / (2.0 * base.ln());
                let high = (d_f64 * (orig_f / (beta_slow * 2.0 * std::f64::consts::PI)).ln())
                    / (2.0 * base.ln());
                let span = (high - low).max(1e-6);
                let ramp = ((i_f64 - low) / span).clamp(0.0, 1.0);
                let interp = inv_freq / factor;
                let extrap = inv_freq;
                (1.0 - ramp) * extrap + ramp * interp
            } else if let Some((factor, low_ff, high_ff, orig_max)) = llama3_params {
                let orig_f = <f64 as FloatElement>::from_count(orig_max);
                let wavelen = 2.0 * std::f64::consts::PI / inv_freq;
                let low_freq_wavelen = orig_f / low_ff;
                let high_freq_wavelen = orig_f / high_ff;
                if wavelen < high_freq_wavelen {
                    inv_freq
                } else if wavelen > low_freq_wavelen {
                    inv_freq / factor
                } else {
                    let smooth = (orig_f / wavelen - low_ff) / (high_ff - low_ff);
                    (1.0 - smooth) * (inv_freq / factor) + smooth * inv_freq
                }
            } else {
                inv_freq
            };
            inv_freqs.push(freq);
        }

        let mut cos_values = vec![T::ZERO; cached_len * d_head];
        let mut sin_values = vec![T::ZERO; cached_len * d_head];
        let mut cos_half_values = vec![T::ZERO; cached_len * half_dim];
        let mut sin_half_values = vec![T::ZERO; cached_len * half_dim];

        for (i, &freq) in inv_freqs.iter().enumerate() {
            for pos in 0..cached_len {
                let eff_pos = effective_position_for(scaling, pos, pos_scale);
                let angle = eff_pos * freq;
                let c = <T as FloatElement>::from_f64(angle.cos() * mscale);
                let s = <T as FloatElement>::from_f64(angle.sin() * mscale);

                // GPT-NeoX/LLaMA stores each frequency in both half-vectors.
                cos_values[pos * d_head + i] = c;
                cos_values[pos * d_head + i + half_dim] = c;
                sin_values[pos * d_head + i] = s;
                sin_values[pos * d_head + i + half_dim] = s;
                cos_half_values[pos * half_dim + i] = c;
                sin_half_values[pos * half_dim + i] = s;
            }
        }
        let cos_table = Tensor::from_slice_on([cached_len, d_head], &cos_values, &backend)?;
        let sin_table = Tensor::from_slice_on([cached_len, d_head], &sin_values, &backend)?;
        let cos_half_table =
            Tensor::from_slice_on([cached_len, half_dim], &cos_half_values, &backend)?;
        let sin_half_table =
            Tensor::from_slice_on([cached_len, half_dim], &sin_half_values, &backend)?;

        Ok(Self {
            cos: cos_table,
            sin: sin_table,
            cos_half: cos_half_table,
            sin_half: sin_half_table,
            inv_freqs,
            pos_scale,
            mscale,
            table_cap: effective_cap,
            max_len,
            d_head,
            scaling,
        })
    }

    /// Attention temperature multiplier (`mscale`) derived from the RoPE scaling configuration.
    ///
    /// **Note:** This factor is already baked into the `cos` and `sin` tables (and
    /// on-demand trig evaluation). Callers must **not** multiply `mscale()` into the
    /// attention softmax scale factor, or it will be cubed (`mscale³`).
    #[must_use]
    pub fn mscale(&self) -> f64 {
        self.mscale
    }

    /// Configured cap on the precomputed device `cos`/`sin` table row count.
    #[must_use]
    pub fn table_cap(&self) -> usize {
        self.table_cap
    }

    /// Actual number of positions cached in the precomputed device `cos`/`sin` tables.
    #[must_use]
    pub fn cached_len(&self) -> usize {
        self.cos.shape().first().copied().unwrap_or(0)
    }

    /// Scaled inverse frequencies (`len == d_head / 2`) stored in `f64`.
    #[must_use]
    pub fn inv_freqs(&self) -> &[f64] {
        &self.inv_freqs
    }

    /// Return a sliced [`RotaryEmbedding`] covering positions `[start..end)`.
    ///
    /// Zero-copy when `end <= self.cached_len()`; evaluates exact `f64` trig
    /// tables on demand when `end` extends past the cached table cap.
    ///
    /// # Errors
    ///
    /// Returns [`ModuleError::ShapeMismatch`] if `start > end` or `end > self.max_len`.
    pub fn slice_window(&self, start: usize, end: usize) -> Result<Self, ModuleError<B::Error>> {
        if start > end {
            return Err(ModuleError::ShapeMismatch {
                module: "RotaryEmbedding",
                parameter: "slice_window start <= end",
                expected: vec![end],
                actual: vec![start],
            });
        }
        if end > self.max_len {
            return Err(ModuleError::ShapeMismatch {
                module: "RotaryEmbedding",
                parameter: "slice_window range",
                expected: vec![self.max_len],
                actual: vec![end],
            });
        }
        let seq_len = end - start;
        let half_dim = self.d_head / 2;
        if end <= self.cached_len() {
            Ok(Self {
                cos: self.cos.slice(&[(start, end), (0, self.d_head)]),
                sin: self.sin.slice(&[(start, end), (0, self.d_head)]),
                cos_half: self.cos_half.slice(&[(start, end), (0, half_dim)]),
                sin_half: self.sin_half.slice(&[(start, end), (0, half_dim)]),
                inv_freqs: self.inv_freqs.clone(),
                pos_scale: self.pos_scale,
                mscale: self.mscale,
                table_cap: seq_len.max(1),
                max_len: seq_len,
                d_head: self.d_head,
                scaling: self.scaling,
            })
        } else {
            let backend = B::default();
            let mut cos_values = vec![T::ZERO; seq_len * self.d_head];
            let mut sin_values = vec![T::ZERO; seq_len * self.d_head];
            let mut cos_half_values = vec![T::ZERO; seq_len * half_dim];
            let mut sin_half_values = vec![T::ZERO; seq_len * half_dim];
            for row in 0..seq_len {
                let eff_pos = self.dca_effective_position(start + row);
                let full_base = row * self.d_head;
                let half_base = row * half_dim;
                for (i, &freq) in self.inv_freqs.iter().enumerate() {
                    let angle = eff_pos * freq;
                    let c = <T as FloatElement>::from_f64(angle.cos() * self.mscale);
                    let s = <T as FloatElement>::from_f64(angle.sin() * self.mscale);
                    cos_values[full_base + i] = c;
                    cos_values[full_base + i + half_dim] = c;
                    sin_values[full_base + i] = s;
                    sin_values[full_base + i + half_dim] = s;
                    cos_half_values[half_base + i] = c;
                    sin_half_values[half_base + i] = s;
                }
            }
            let cos = Tensor::from_slice_on([seq_len, self.d_head], &cos_values, &backend)?;
            let sin = Tensor::from_slice_on([seq_len, self.d_head], &sin_values, &backend)?;
            let cos_half = Tensor::from_slice_on([seq_len, half_dim], &cos_half_values, &backend)?;
            let sin_half = Tensor::from_slice_on([seq_len, half_dim], &sin_half_values, &backend)?;
            Ok(Self {
                cos,
                sin,
                cos_half,
                sin_half,
                inv_freqs: self.inv_freqs.clone(),
                pos_scale: self.pos_scale,
                mscale: self.mscale,
                table_cap: seq_len.max(1),
                max_len: seq_len,
                d_head: self.d_head,
                scaling: self.scaling,
            })
        }
    }

    /// Effective rotary position mapped for `pos`.
    ///
    /// Always strictly monotonic (`pos as f64 * pos_scale`) for all scalings
    /// including [`RopeScaling::DualChunkYarn`] so `cos`/`sin` tables never
    /// collide or jump backward across chunk boundaries. For 3-mode Dual Chunk
    /// Attention relative distances, use [`dca_relative_distance`].
    #[must_use]
    pub fn dca_effective_position(&self, pos: usize) -> f64 {
        effective_position_for(self.scaling, pos, self.pos_scale)
    }

    /// Compute exact `[seq_len, d_head]` `(cos, sin)` tensors on demand using
    /// `f64` trig for positions `start_pos..start_pos + seq_len`.
    fn compute_cos_sin_range(
        &self,
        start_pos: usize,
        seq_len: usize,
        backend: &B,
    ) -> Result<CosSinPair<T, B>, ModuleError<B::Error>> {
        let half_dim = self.d_head / 2;
        let mut cos_values = vec![T::ZERO; seq_len * self.d_head];
        let mut sin_values = vec![T::ZERO; seq_len * self.d_head];
        for row in 0..seq_len {
            let eff_pos = self.dca_effective_position(start_pos + row);
            let base_idx = row * self.d_head;
            for (i, &freq) in self.inv_freqs.iter().enumerate() {
                let angle = eff_pos * freq;
                let c = <T as FloatElement>::from_f64(angle.cos() * self.mscale);
                let s = <T as FloatElement>::from_f64(angle.sin() * self.mscale);
                cos_values[base_idx + i] = c;
                cos_values[base_idx + i + half_dim] = c;
                sin_values[base_idx + i] = s;
                sin_values[base_idx + i + half_dim] = s;
            }
        }
        let cos_t = Tensor::from_slice_on([seq_len, self.d_head], &cos_values, backend)?;
        let sin_t = Tensor::from_slice_on([seq_len, self.d_head], &sin_values, backend)?;
        Ok((cos_t, sin_t))
    }

    /// Compute exact `[positions.len(), d_head]` `(cos, sin)` tensors on demand
    /// using `f64` trig for arbitrary explicit position indices.
    fn compute_cos_sin_for_positions(
        &self,
        positions: &[usize],
        backend: &B,
    ) -> Result<CosSinPair<T, B>, ModuleError<B::Error>> {
        let seq_len = positions.len();
        let half_dim = self.d_head / 2;
        let mut cos_values = vec![T::ZERO; seq_len * self.d_head];
        let mut sin_values = vec![T::ZERO; seq_len * self.d_head];
        for (row, &pos) in positions.iter().enumerate() {
            let eff_pos = self.dca_effective_position(pos);
            let base_idx = row * self.d_head;
            for (i, &freq) in self.inv_freqs.iter().enumerate() {
                let angle = eff_pos * freq;
                let c = <T as FloatElement>::from_f64(angle.cos() * self.mscale);
                let s = <T as FloatElement>::from_f64(angle.sin() * self.mscale);
                cos_values[base_idx + i] = c;
                cos_values[base_idx + i + half_dim] = c;
                sin_values[base_idx + i] = s;
                sin_values[base_idx + i + half_dim] = s;
            }
        }
        let cos_t = Tensor::from_slice_on([seq_len, self.d_head], &cos_values, backend)?;
        let sin_t = Tensor::from_slice_on([seq_len, self.d_head], &sin_values, backend)?;
        Ok((cos_t, sin_t))
    }

    /// Forward pass applying RoPE starting at position `0`.
    pub fn forward(&self, x: &Var<T, B>) -> Result<Var<T, B>, ModuleError<B::Error>>
    where
        B: coeus_ops::RotateHalfOps<T>,
        T: coeus_cpu::RealScalar,
    {
        self.forward_with_offset(x, 0)
    }

    /// Forward pass applying RoPE starting at `position_offset` (for KV-cached decoding).
    ///
    /// `x` is assumed to have shape `[batch, seq_len, num_heads, d_head]` or any shape
    /// where dimension 1 is `seq_len` and the last dimension is `d_head`.
    ///
    /// # Errors
    ///
    /// Returns [`ModuleError::InvalidRank`] if rank < 3, or
    /// [`ModuleError::ShapeMismatch`] if `d_head` differs or
    /// `position_offset + seq_len > self.max_len`.
    pub fn forward_with_offset(
        &self,
        x: &Var<T, B>,
        position_offset: usize,
    ) -> Result<Var<T, B>, ModuleError<B::Error>>
    where
        B: coeus_ops::RotateHalfOps<T>,
        T: coeus_cpu::RealScalar,
    {
        let shape = x.tensor.shape();
        let ndim = shape.len();
        if ndim < 3 {
            return Err(ModuleError::InvalidRank {
                module: "RotaryEmbedding",
                expected: "at least 3",
                actual: ndim,
            });
        }
        let seq_len = shape[1];
        let d_head = shape[ndim - 1];
        if d_head != self.d_head {
            return Err(ModuleError::ShapeMismatch {
                module: "RotaryEmbedding",
                parameter: "input last dimension",
                expected: vec![self.d_head],
                actual: vec![d_head],
            });
        }
        let end =
            position_offset
                .checked_add(seq_len)
                .ok_or_else(|| ModuleError::ShapeMismatch {
                    module: "RotaryEmbedding",
                    parameter: "position_offset + seq_len overflow",
                    expected: vec![self.max_len],
                    actual: vec![usize::MAX],
                })?;
        if end > self.max_len {
            return Err(ModuleError::ShapeMismatch {
                module: "RotaryEmbedding",
                parameter: "input sequence end position",
                expected: vec![self.max_len],
                actual: vec![end],
            });
        }

        let cached_len = self.cached_len();
        // Fast fused path for single-token `[B, 1, H, D]`, whose contiguous layout
        // matches heads-first `[B, H, 1, D]`, when covered by the precomputed table.
        if !coeus_autograd::is_grad_enabled() && ndim == 4 && seq_len == 1 && end <= cached_len {
            let batch = shape[0];
            let heads = shape[2];
            if let Some(out) =
                self.try_fused_rope_heads_first(&x.tensor, batch, heads, 1, position_offset)?
            {
                let out = out.reshape([batch, 1, heads, d_head]);
                return Ok(Var::new(out, false)?);
            }
        }

        let (cos_slice, sin_slice) = if end <= cached_len {
            (
                extract_pe_slice(&self.cos, position_offset, end, self.d_head),
                extract_pe_slice(&self.sin, position_offset, end, self.d_head),
            )
        } else {
            let backend = B::default();
            self.compute_cos_sin_range(position_offset, seq_len, &backend)?
        };

        let mut broadcast_shape = vec![1; ndim];
        broadcast_shape[1] = seq_len;
        broadcast_shape[ndim - 1] = d_head;

        let cos_var = Var::new(cos_slice.reshape(broadcast_shape.clone()), false)?;
        let sin_var = Var::new(sin_slice.reshape(broadcast_shape), false)?;

        let x_cos = coeus_autograd::mul(x, &cos_var)?;
        let rx = coeus_autograd::rotate_half(x).map_err(|source| ModuleError::Backend {
            module: "RotaryEmbedding",
            source,
        })?;
        let rx_sin = coeus_autograd::mul(&rx, &sin_var)?;

        Ok(coeus_autograd::add(&x_cos, &rx_sin)?)
    }

    /// Attempt fused NeoX half-rotated RoPE on a heads-first `[batch, heads, seq_len, d_head]`
    /// tensor when `x`, `cos_half`, and `sin_half` are compact zero-offset buffers.
    fn try_fused_rope_heads_first(
        &self,
        x: &Tensor<T, B>,
        batch: usize,
        heads: usize,
        seq_len: usize,
        position_offset: usize,
    ) -> Result<Option<Tensor<T, B>>, ModuleError<B::Error>>
    where
        B: coeus_ops::RotateHalfOps<T>,
    {
        let half = self.d_head / 2;
        let end = position_offset.checked_add(seq_len);
        let Some(end) = end else {
            return Ok(None);
        };
        if end > self.cached_len() {
            return Ok(None);
        }
        let Some(min_table) = end.checked_mul(half) else {
            return Ok(None);
        };
        let x_ok = x.is_contiguous() && x.layout().offset() == 0 && x.storage().len() == x.numel();
        let cos_ok = self.cos_half.is_contiguous()
            && self.cos_half.layout().offset() == 0
            && self.cos_half.shape().len() == 2
            && self.cos_half.shape()[1] == half
            && self.cos_half.storage().len() >= min_table;
        let sin_ok = self.sin_half.is_contiguous()
            && self.sin_half.layout().offset() == 0
            && self.sin_half.shape() == self.cos_half.shape()
            && self.sin_half.storage().len() == self.cos_half.storage().len();
        if !(x_ok && cos_ok && sin_ok) {
            return Ok(None);
        }
        let backend = B::default();
        let Some(res) = backend.try_rope_storage(
            x.storage(),
            self.cos_half.storage(),
            self.sin_half.storage(),
            batch,
            heads,
            seq_len,
            self.d_head,
            position_offset,
        ) else {
            return Ok(None);
        };
        let out_buf = res.map_err(|source| ModuleError::Backend {
            module: "RotaryEmbedding",
            source,
        })?;
        let out_layout = coeus_core::Layout::new(coeus_core::Shape::from(vec![
            batch,
            heads,
            seq_len,
            self.d_head,
        ]));
        Ok(Some(Tensor::from_raw_parts(out_buf, out_layout)))
    }

    /// Forward pass applying RoPE to heads-first `[batch, heads, seq_len, d_head]`
    /// starting at `position_offset`.
    ///
    /// Uses the fused `try_rope_storage` kernel when gradients are disabled and
    /// buffers are compact zero-offset; otherwise permutes to `[batch, seq_len, heads, d_head]`,
    /// delegates to [`Self::forward_with_offset`], and permutes back.
    ///
    /// # Errors
    ///
    /// Returns [`ModuleError::InvalidRank`] if rank != 4, or
    /// [`ModuleError::ShapeMismatch`] if `d_head` differs or
    /// `position_offset + seq_len > self.max_len`.
    pub fn forward_heads_first_with_offset(
        &self,
        x: &Var<T, B>,
        position_offset: usize,
    ) -> Result<Var<T, B>, ModuleError<B::Error>>
    where
        B: coeus_ops::RotateHalfOps<T>,
        T: coeus_cpu::RealScalar,
    {
        let shape = x.tensor.shape();
        if shape.len() != 4 {
            return Err(ModuleError::InvalidRank {
                module: "RotaryEmbedding",
                expected: "4 (heads-first)",
                actual: shape.len(),
            });
        }
        let batch = shape[0];
        let heads = shape[1];
        let seq_len = shape[2];
        let d_head = shape[3];
        if d_head != self.d_head {
            return Err(ModuleError::ShapeMismatch {
                module: "RotaryEmbedding",
                parameter: "input last dimension",
                expected: vec![self.d_head],
                actual: vec![d_head],
            });
        }
        let end =
            position_offset
                .checked_add(seq_len)
                .ok_or_else(|| ModuleError::ShapeMismatch {
                    module: "RotaryEmbedding",
                    parameter: "position_offset + seq_len overflow",
                    expected: vec![self.max_len],
                    actual: vec![usize::MAX],
                })?;
        if end > self.max_len {
            return Err(ModuleError::ShapeMismatch {
                module: "RotaryEmbedding",
                parameter: "input sequence end position",
                expected: vec![self.max_len],
                actual: vec![end],
            });
        }
        if !coeus_autograd::is_grad_enabled() {
            if let Some(out) =
                self.try_fused_rope_heads_first(&x.tensor, batch, heads, seq_len, position_offset)?
            {
                return Ok(Var::new(out, false)?);
            }
        }
        let seq_first = coeus_autograd::permute(x, &[0, 2, 1, 3])?;
        let rotated = self.forward_with_offset(&seq_first, position_offset)?;
        Ok(coeus_autograd::permute(&rotated, &[0, 2, 1, 3])?)
    }

    /// Forward pass applying RoPE using device-resident `u32` position indices.
    ///
    /// Gathers `cos`/`sin` rows via [`coeus_ops::embedding_on_device`] without
    /// downloading the precomputed tables to the host. `positions` must be rank-1
    /// with length equal to `x.shape()[1]`.
    ///
    /// **Important:** Because indices remain device-resident, every index in
    /// `positions` must be strictly `< self.cached_len()` (no on-demand fallback
    /// for indices in `[cached_len, max_len)`). Use [`Self::forward_with_positions`]
    /// if host positions may exceed `table_cap`.
    ///
    /// # Errors
    ///
    /// Returns [`ModuleError::InvalidRank`] if `x` has rank < 3 or `positions` is
    /// not rank-1, [`ModuleError::ShapeMismatch`] if dimensions disagree, or
    /// [`ModuleError::Backend`] if the backend gather kernel rejects an
    /// out-of-range position index.
    pub fn forward_with_positions_u32_device(
        &self,
        x: &Var<T, B>,
        positions: &Tensor<u32, B>,
    ) -> Result<Var<T, B>, ModuleError<B::Error>>
    where
        B: coeus_ops::RotateHalfOps<T> + coeus_ops::EmbeddingOps<T>,
        B::Error: From<coeus_core::BackendError>,
        T: coeus_cpu::RealScalar,
    {
        let shape = x.tensor.shape();
        let ndim = shape.len();
        if ndim < 3 {
            return Err(ModuleError::InvalidRank {
                module: "RotaryEmbedding",
                expected: "at least 3",
                actual: ndim,
            });
        }
        let pos_shape = positions.shape();
        if pos_shape.len() != 1 {
            return Err(ModuleError::InvalidRank {
                module: "RotaryEmbedding",
                expected: "1 (positions)",
                actual: pos_shape.len(),
            });
        }
        let seq_len = shape[1];
        let d_head = shape[ndim - 1];
        if d_head != self.d_head {
            return Err(ModuleError::ShapeMismatch {
                module: "RotaryEmbedding",
                parameter: "input last dimension",
                expected: vec![self.d_head],
                actual: vec![d_head],
            });
        }
        if pos_shape[0] != seq_len {
            return Err(ModuleError::ShapeMismatch {
                module: "RotaryEmbedding",
                parameter: "positions length",
                expected: vec![seq_len],
                actual: vec![pos_shape[0]],
            });
        }
        let backend = B::default();
        let cos_gathered = coeus_ops::embedding_on_device(&self.cos, positions, &backend)?;
        let sin_gathered = coeus_ops::embedding_on_device(&self.sin, positions, &backend)?;

        let mut broadcast_shape = vec![1; ndim];
        broadcast_shape[1] = seq_len;
        broadcast_shape[ndim - 1] = d_head;

        let cos_var = Var::new(cos_gathered.reshape(broadcast_shape.clone()), false)?;
        let sin_var = Var::new(sin_gathered.reshape(broadcast_shape), false)?;

        let x_cos = coeus_autograd::mul(x, &cos_var)?;
        let rx = coeus_autograd::rotate_half(x).map_err(|source| ModuleError::Backend {
            module: "RotaryEmbedding",
            source,
        })?;
        let rx_sin = coeus_autograd::mul(&rx, &sin_var)?;

        Ok(coeus_autograd::add(&x_cos, &rx_sin)?)
    }

    /// Forward pass applying RoPE using explicit per-token `positions` (for packed
    /// or non-contiguous sequences). `positions.len()` must equal `x.shape()[1]`.
    ///
    /// Validates shapes and bounds on the host before uploading the `u32`
    /// position vector and dispatching zero-readback
    /// [`coeus_ops::embedding_on_device_unchecked`].
    ///
    /// # Errors
    ///
    /// Returns [`ModuleError::InvalidRank`] if `x` has rank < 3, or
    /// [`ModuleError::ShapeMismatch`] if any position is out of range or
    /// lengths disagree.
    pub fn forward_with_positions(
        &self,
        x: &Var<T, B>,
        positions: &[usize],
    ) -> Result<Var<T, B>, ModuleError<B::Error>>
    where
        B: coeus_ops::RotateHalfOps<T> + coeus_ops::EmbeddingOps<T>,
        B::Error: From<coeus_core::BackendError>,
        T: coeus_cpu::RealScalar,
    {
        let shape = x.tensor.shape();
        let ndim = shape.len();
        if ndim < 3 {
            return Err(ModuleError::InvalidRank {
                module: "RotaryEmbedding",
                expected: "at least 3",
                actual: ndim,
            });
        }
        let seq_len = shape[1];
        let d_head = shape[ndim - 1];
        if d_head != self.d_head {
            return Err(ModuleError::ShapeMismatch {
                module: "RotaryEmbedding",
                parameter: "input last dimension",
                expected: vec![self.d_head],
                actual: vec![d_head],
            });
        }
        if positions.len() != seq_len {
            return Err(ModuleError::ShapeMismatch {
                module: "RotaryEmbedding",
                parameter: "positions length",
                expected: vec![seq_len],
                actual: vec![positions.len()],
            });
        }
        let cached_len = self
            .cached_len()
            .min(self.sin.shape().first().copied().unwrap_or(0));
        let mut all_cached = true;
        let mut pos_u32 = Vec::with_capacity(positions.len());
        for &pos in positions {
            if pos >= self.max_len {
                return Err(ModuleError::ShapeMismatch {
                    module: "RotaryEmbedding",
                    parameter: "position index",
                    expected: vec![self.max_len],
                    actual: vec![pos],
                });
            }
            if pos >= cached_len {
                all_cached = false;
            }
            if all_cached {
                let idx = u32::try_from(pos).map_err(|_| ModuleError::ShapeMismatch {
                    module: "RotaryEmbedding",
                    parameter: "position index fits in u32",
                    expected: vec![u32::MAX as usize],
                    actual: vec![pos],
                })?;
                pos_u32.push(idx);
            }
        }
        let backend = B::default();
        let (cos_gathered, sin_gathered) = if all_cached {
            let pos_tensor = Tensor::from_slice_on([pos_u32.len()], &pos_u32, &backend)?;
            // Positions were bounds-checked against `min(cached_len, cos.rows, sin.rows)` above.
            (
                coeus_ops::embedding_on_device_unchecked(&self.cos, &pos_tensor, &backend)?,
                coeus_ops::embedding_on_device_unchecked(&self.sin, &pos_tensor, &backend)?,
            )
        } else {
            self.compute_cos_sin_for_positions(positions, &backend)?
        };

        let mut broadcast_shape = vec![1; ndim];
        broadcast_shape[1] = seq_len;
        broadcast_shape[ndim - 1] = d_head;

        let cos_var = Var::new(cos_gathered.reshape(broadcast_shape.clone()), false)?;
        let sin_var = Var::new(sin_gathered.reshape(broadcast_shape), false)?;

        let x_cos = coeus_autograd::mul(x, &cos_var)?;
        let rx = coeus_autograd::rotate_half(x).map_err(|source| ModuleError::Backend {
            module: "RotaryEmbedding",
            source,
        })?;
        let rx_sin = coeus_autograd::mul(&rx, &sin_var)?;

        Ok(coeus_autograd::add(&x_cos, &rx_sin)?)
    }
}

impl<T: Float + coeus_cpu::RealScalar, B: coeus_ops::BackendOps<T> + Default> Module<T, B>
    for RotaryEmbedding<T, B>
where
    B: coeus_ops::RotateHalfOps<T>,
{
    fn parameters(&self) -> Vec<Var<T, B>> {
        vec![]
    }

    fn forward(&self, input: &Var<T, B>) -> Result<Var<T, B>, ModuleError<B::Error>> {
        self.forward_with_offset(input, 0)
    }
}

fn validate_yarn_params<E: std::error::Error + 'static>(
    base: f64,
    factor: f64,
    original_max_position_embeddings: usize,
    beta_fast: f64,
    beta_slow: f64,
) -> Result<(), crate::init::InitializationError<E>> {
    if base <= 1.0 {
        return Err(crate::init::InitializationError::NonFiniteParameter {
            parameter: "rope_yarn_base",
            value: base,
        });
    }
    if !factor.is_finite() || factor < 1.0 {
        return Err(crate::init::InitializationError::NonFiniteParameter {
            parameter: "rope_yarn_factor",
            value: factor,
        });
    }
    if original_max_position_embeddings == 0 {
        return Err(crate::init::InitializationError::InvalidFan {
            parameter: "rope_yarn_original_max_position_embeddings",
            value: 0,
        });
    }
    if !beta_fast.is_finite() || beta_fast <= 0.0 {
        return Err(crate::init::InitializationError::NonFiniteParameter {
            parameter: "rope_yarn_beta_fast",
            value: beta_fast,
        });
    }
    if !beta_slow.is_finite() || beta_slow <= 0.0 || beta_fast <= beta_slow {
        return Err(crate::init::InitializationError::NonFiniteParameter {
            parameter: "rope_yarn_beta_slow",
            value: beta_slow,
        });
    }
    Ok(())
}

/// Compute the 3-mode Dual Chunk Attention (DCA) relative rotary distance
/// between query position `q_pos` and key position `k_pos` (`q_pos >= k_pos`).
///
/// - **Intra-chunk** (`q_pos / chunk_size == k_pos / chunk_size`): exact `q_pos - k_pos`.
/// - **Successive-chunk local window** (`q_pos - k_pos <= local_window`): exact `q_pos - k_pos`.
/// - **Inter-chunk** (earlier chunk beyond `local_window`): capped at `chunk_size.max(local_window)`.
#[must_use]
pub fn dca_relative_distance(
    q_pos: usize,
    k_pos: usize,
    chunk_size: usize,
    local_window: usize,
) -> usize {
    let cs = chunk_size.max(1);
    let lw = local_window.max(1);
    let dist = q_pos.saturating_sub(k_pos);
    if q_pos / cs == k_pos / cs || dist <= lw {
        dist
    } else {
        cs.max(lw)
    }
}

fn effective_position_for(_scaling: RopeScaling, pos: usize, pos_scale: f64) -> f64 {
    <f64 as FloatElement>::from_count(pos) * pos_scale
}

fn extract_pe_slice<T: Float, B: coeus_ops::BackendOps<T> + Default>(
    table: &Tensor<T, B>,
    start: usize,
    end: usize,
    d_model: usize,
) -> Tensor<T, B> {
    table.slice(&[(start, end), (0, d_model)])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_send_sync<U: Send + Sync + Clone>() {}

    #[test]
    fn capped_rope_1m_memory_and_exact_trig_parity() {
        assert_send_sync::<RotaryEmbedding<f32, MoiraiBackend>>();

        let max_len = 1_048_576_usize;
        let table_cap = 4096_usize;
        let d_head = 128_usize;
        let base = 1_000_000.0_f64;
        let rope = RotaryEmbedding::<f32, MoiraiBackend>::with_scaling_capped(
            max_len,
            table_cap,
            d_head,
            base,
            RopeScaling::None,
        )
        .expect("build capped 1M rope");

        assert_eq!(rope.cached_len(), table_cap);
        assert_eq!(rope.table_cap(), table_cap);
        assert_eq!(rope.max_len, max_len);
        assert_eq!(rope.cos.numel(), table_cap * d_head);
        assert_eq!(rope.sin.numel(), table_cap * d_head);
        assert_eq!(rope.cos_half.numel(), table_cap * (d_head / 2));
        assert_eq!(rope.sin_half.numel(), table_cap * (d_head / 2));

        let total_bytes =
            (rope.cos.numel() + rope.sin.numel() + rope.cos_half.numel() + rope.sin_half.numel())
                * std::mem::size_of::<f32>();
        assert!(
            total_bytes <= 6 * 1024 * 1024,
            "expected <= 6 MiB, got {total_bytes} bytes"
        );

        let backend = MoiraiBackend;
        let half = d_head / 2;
        let mut x_vals = vec![0.0_f32; d_head];
        for (i, v) in x_vals.iter_mut().enumerate() {
            *v = ((i as f32) * 0.13).sin() + 0.5;
        }
        let x_var = Var::new(
            Tensor::from_slice_on([1, 1, 1, d_head], &x_vals, &backend).expect("x tensor"),
            false,
        )
        .expect("x var");

        for &pos in &[0_usize, 4095, 4096, 131_072, 1_048_575] {
            let out = rope
                .forward_with_offset(&x_var, pos)
                .expect("forward_with_offset");
            let actual = out.tensor.to_vec().expect("out to_vec");
            let mut max_diff = 0.0_f64;
            for i in 0..half {
                let freq = base.powf(-2.0 * (i as f64) / (d_head as f64));
                let angle = (pos as f64) * freq;
                let c = angle.cos();
                let s = angle.sin();
                let x1 = f64::from(x_vals[i]);
                let x2 = f64::from(x_vals[i + half]);
                let exp1 = x1 * c - x2 * s;
                let exp2 = x2 * c + x1 * s;
                max_diff = max_diff.max((f64::from(actual[i]) - exp1).abs());
                max_diff = max_diff.max((f64::from(actual[i + half]) - exp2).abs());
            }
            assert!(max_diff < 1e-5, "pos {pos}: max_diff {max_diff} >= 1e-5");
        }
    }

    #[test]
    fn dual_chunk_yarn_validation_and_bounded_distance() {
        let base = 1_000_000.0;
        assert!(RotaryEmbedding::<f32, MoiraiBackend>::with_scaling_capped(
            16,
            8,
            8,
            base,
            RopeScaling::DualChunkYarn {
                factor: 4.0,
                original_max_position_embeddings: 4096,
                beta_fast: 32.0,
                beta_slow: 1.0,
                chunk_size: 0,
                local_window: 512,
            }
        )
        .is_err());

        assert!(RotaryEmbedding::<f32, MoiraiBackend>::with_scaling_capped(
            16,
            8,
            8,
            base,
            RopeScaling::DualChunkYarn {
                factor: 4.0,
                original_max_position_embeddings: 4096,
                beta_fast: 32.0,
                beta_slow: 1.0,
                chunk_size: 4096,
                local_window: 0,
            }
        )
        .is_err());

        assert!(RotaryEmbedding::<f32, MoiraiBackend>::with_scaling_capped(
            16,
            8,
            8,
            base,
            RopeScaling::DualChunkYarn {
                factor: 0.5,
                original_max_position_embeddings: 4096,
                beta_fast: 32.0,
                beta_slow: 1.0,
                chunk_size: 4096,
                local_window: 512,
            }
        )
        .is_err());

        assert!(RotaryEmbedding::<f32, MoiraiBackend>::with_scaling_capped(
            16,
            8,
            8,
            1.0,
            RopeScaling::DualChunkYarn {
                factor: 4.0,
                original_max_position_embeddings: 4096,
                beta_fast: 32.0,
                beta_slow: 1.0,
                chunk_size: 4096,
                local_window: 512,
            }
        )
        .is_err());

        let chunk_size = 4096_usize;
        let local_window = 512_usize;
        let rope = RotaryEmbedding::<f32, MoiraiBackend>::with_scaling_capped(
            1_048_576,
            1024,
            16,
            base,
            RopeScaling::DualChunkYarn {
                factor: 256.0,
                original_max_position_embeddings: 4096,
                beta_fast: 32.0,
                beta_slow: 1.0,
                chunk_size,
                local_window,
            },
        )
        .expect("build DualChunkYarn rope");
        assert!(rope.mscale() > 1.0);
        // Effective positions are strictly monotonic with zero cross-chunk collisions.
        let p0 = rope.dca_effective_position(0);
        let p4095 = rope.dca_effective_position(4095);
        let p4096 = rope.dca_effective_position(4096);
        let p8192 = rope.dca_effective_position(8192);
        let p1m = rope.dca_effective_position(1_000_000);
        assert!(p0 < p4095 && p4095 < p4096 && p4096 < p8192 && p8192 < p1m);
        assert!((p4096 - p4095 - 1.0).abs() < 1e-12);
        assert!(p1m.is_finite());

        // Exact 3-mode DCA relative distance helper checks.
        // 1. Intra-chunk
        assert_eq!(dca_relative_distance(100, 20, chunk_size, local_window), 80);
        // 2. Successive-chunk local window across chunk boundary
        assert_eq!(
            dca_relative_distance(4200, 4000, chunk_size, local_window),
            200
        );
        // 3. Inter-chunk capped distance
        assert_eq!(
            dca_relative_distance(1_000_000, 0, chunk_size, local_window),
            chunk_size.max(local_window)
        );

        let backend = MoiraiBackend;
        let x = Var::new(
            Tensor::full_on([1, 2, 1, 16], 1.0_f32, &backend).expect("x tensor"),
            false,
        )
        .expect("x var");
        let y = rope
            .forward_with_positions(&x, &[12, 1_000_000])
            .expect("forward_with_positions beyond cap");
        let vals = y.tensor.to_vec().expect("y to_vec");
        assert!(vals.iter().all(|v| v.is_finite()));

        // Verify slice_window rejects start > end and builds compact contiguous half tables beyond cap.
        assert!(rope.slice_window(10, 5).is_err());
        let win = rope
            .slice_window(5000, 5004)
            .expect("uncached slice_window");
        assert_eq!(win.cached_len(), 4);
        assert!(win.cos_half.is_contiguous());
        assert_eq!(win.cos_half.layout().offset(), 0);
        assert_eq!(win.cos_half.storage().len(), 4 * 8);
    }
}
