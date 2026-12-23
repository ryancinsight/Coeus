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
}

/// Rotary Positional Embedding (RoPE) layer.
///
/// Precomputes `cos` and `sin` tables of shape `[max_len, d_head]`,
/// and applies them to query/key tensors of shape `[batch, seq_len, num_heads, d_head]`.
#[derive(Clone)]
pub struct RotaryEmbedding<T: Scalar, B: coeus_ops::BackendOps<T> + Default = MoiraiBackend> {
    /// Precomputed cos table: `[max_len, d_head]`.
    pub cos: Tensor<T, B>,
    /// Precomputed sin table: `[max_len, d_head]`.
    pub sin: Tensor<T, B>,
    /// Precomputed half-width cos table: `[max_len, d_head / 2]` for fused RoPE kernels.
    pub cos_half: Tensor<T, B>,
    /// Precomputed half-width sin table: `[max_len, d_head / 2]` for fused RoPE kernels.
    pub sin_half: Tensor<T, B>,
    /// Maximum sequence length supported by the precomputed tables.
    pub max_len: usize,
    /// Dimension per attention head (must be even).
    pub d_head: usize,
    /// Scaling strategy used to construct the tables.
    pub scaling: RopeScaling,
}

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
    /// # Errors
    ///
    /// Returns [`crate::init::InitializationError`] if backend table upload fails.
    pub fn with_scaling(
        max_len: usize,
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

        let mut cos_values = vec![T::ZERO; max_len * d_head];
        let mut sin_values = vec![T::ZERO; max_len * d_head];
        let mut cos_half_values = vec![T::ZERO; max_len * half_dim];
        let mut sin_half_values = vec![T::ZERO; max_len * half_dim];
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

            for pos in 0..max_len {
                let angle = <f64 as FloatElement>::from_count(pos) * pos_scale * freq;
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
        let cos_table = Tensor::from_slice_on([max_len, d_head], &cos_values, &backend)?;
        let sin_table = Tensor::from_slice_on([max_len, d_head], &sin_values, &backend)?;
        let cos_half_table =
            Tensor::from_slice_on([max_len, half_dim], &cos_half_values, &backend)?;
        let sin_half_table =
            Tensor::from_slice_on([max_len, half_dim], &sin_half_values, &backend)?;

        Ok(Self {
            cos: cos_table,
            sin: sin_table,
            cos_half: cos_half_table,
            sin_half: sin_half_table,
            max_len,
            d_head,
            scaling,
        })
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

        // Fast fused path for single-token `[B, 1, H, D]`, whose contiguous layout
        // matches heads-first `[B, H, 1, D]`.
        if !coeus_autograd::is_grad_enabled() && ndim == 4 && seq_len == 1 {
            let batch = shape[0];
            let heads = shape[2];
            if let Some(out) =
                self.try_fused_rope_heads_first(&x.tensor, batch, heads, 1, position_offset)?
            {
                let out = out.reshape([batch, 1, heads, d_head]);
                return Ok(Var::new(out, false)?);
            }
        }

        let cos_slice = extract_pe_slice(&self.cos, position_offset, end, self.d_head);
        let sin_slice = extract_pe_slice(&self.sin, position_offset, end, self.d_head);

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
        let min_table = position_offset
            .checked_add(seq_len)
            .and_then(|end| end.checked_mul(half));
        let Some(min_table) = min_table else {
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
        let pos_limit = self
            .max_len
            .min(self.cos.shape().first().copied().unwrap_or(0))
            .min(self.sin.shape().first().copied().unwrap_or(0));
        let mut pos_u32 = Vec::with_capacity(positions.len());
        for &pos in positions {
            if pos >= pos_limit {
                return Err(ModuleError::ShapeMismatch {
                    module: "RotaryEmbedding",
                    parameter: "position index",
                    expected: vec![pos_limit],
                    actual: vec![pos],
                });
            }
            let idx = u32::try_from(pos).map_err(|_| ModuleError::ShapeMismatch {
                module: "RotaryEmbedding",
                parameter: "position index fits in u32",
                expected: vec![u32::MAX as usize],
                actual: vec![pos],
            })?;
            pos_u32.push(idx);
        }
        let backend = B::default();
        let pos_tensor = Tensor::from_slice_on([pos_u32.len()], &pos_u32, &backend)?;
        // Positions were bounds-checked against `min(max_len, cos.rows, sin.rows)` above.
        let cos_gathered =
            coeus_ops::embedding_on_device_unchecked(&self.cos, &pos_tensor, &backend)?;
        let sin_gathered =
            coeus_ops::embedding_on_device_unchecked(&self.sin, &pos_tensor, &backend)?;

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

fn extract_pe_slice<T: Float, B: coeus_ops::BackendOps<T> + Default>(
    table: &Tensor<T, B>,
    start: usize,
    end: usize,
    d_model: usize,
) -> Tensor<T, B> {
    table.slice(&[(start, end), (0, d_model)])
}
