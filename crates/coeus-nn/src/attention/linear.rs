//! True $O(N)$ linear-time sequence mixing layers:
//! - [`RecurrentState`]: constant-memory $O(H \cdot d_k \cdot d_v)$ state container
//!   (zero growing KV cache).
//! - [`GatedLinearAttention`] (GLA): scalar-per-head gated linear attention with
//!   exact $O(1)$ recurrent decode and overflow-free chunkwise-parallel training.
//! - [`GatedDeltaNet`] (GDN): gated delta-rule recurrence with L2-normalized
//!   `q`/`k`, output RMSNorm + SiLU gate, exact $O(1)$ recurrent decode, and
//!   exact overflow-free chunkwise-parallel WY training via the nilpotent Euler
//!   product $(I + A)^{-1} = \prod_m (I + (-1)^{\delta_{m,0}} A^{2^m})$.
//!
//! All forward and backward passes use strictly backend-generic autograd ops
//! with zero `CpuAddressableStorage` bounds so they execute identically on CPU
//! and GPU backends.

use crate::init::InitializationError;
use crate::linear::Linear;
use crate::module::{prefixed_parameters, Module, ModuleError};
use crate::normalization::RMSNorm;
use coeus_autograd::{BackwardNode, GradBuffer, Var};
use coeus_core::{Float, FloatElement, MoiraiBackend, Scalar};
use coeus_tensor::Tensor;
use std::sync::Arc;

/// Default chunk size used for chunkwise-parallel GLA/GDN training and prefill.
pub const LINEAR_ATTN_CHUNK_SIZE: usize = 32;

/// Constant-memory recurrent state `[batch * n_heads, d_v, d_k]` for
/// [`GatedLinearAttention`] and [`GatedDeltaNet`].
#[derive(Clone)]
pub struct RecurrentState<T: Scalar, B: coeus_ops::BackendOps<T> + Default = MoiraiBackend> {
    /// Active state matrix `[batch * n_heads, d_v, d_k]`, or `None` when freshly reset.
    pub state: Option<Tensor<T, B>>,
    /// Number of tokens processed into this state since creation/reset.
    total_seen: usize,
}

impl<T: Scalar, B: coeus_ops::BackendOps<T> + Default> Default for RecurrentState<T, B> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Scalar, B: coeus_ops::BackendOps<T> + Default> RecurrentState<T, B> {
    /// Create an empty zero-state container.
    #[must_use]
    pub fn new() -> Self {
        Self {
            state: None,
            total_seen: 0,
        }
    }

    /// Total logical tokens absorbed since creation or last [`Self::reset`].
    #[must_use]
    pub fn total_seen(&self) -> usize {
        self.total_seen
    }

    /// Reset the state back to empty (equivalent to all zeros).
    pub fn reset(&mut self) {
        self.state = None;
        self.total_seen = 0;
    }

    /// Record `delta` processed tokens.
    pub fn advance(&mut self, delta: usize) {
        self.total_seen = self.total_seen.saturating_add(delta);
    }

    /// Return the current state tensor, allocating a zero state if empty.
    ///
    /// # Errors
    ///
    /// Returns a backend error if zero allocation fails.
    pub fn get_or_zero(
        &self,
        bh: usize,
        d_v: usize,
        d_k: usize,
        backend: &B,
    ) -> Result<Tensor<T, B>, B::Error> {
        match &self.state {
            Some(s) => Ok(s.clone()),
            None => Tensor::zeros_on([bh, d_v, d_k], backend),
        }
    }
}

/// Backend-generic autograd node concatenating rank-3 tensors `[bh, L_i, d]`
/// along axis 1 via `coeus_ops::cat_on_device` (zero `CpuAddressableStorage`).
struct CatDim1Node<T: Scalar, B: coeus_ops::BackendOps<T> + coeus_ops::CatOps<T> + Default> {
    output_grad: Arc<GradBuffer<T, B>>,
    inputs: Vec<Var<T, B>>,
    bh: usize,
    d: usize,
    lengths: Vec<usize>,
}

impl<T: Scalar, B: coeus_ops::BackendOps<T> + coeus_ops::CatOps<T> + Default> BackwardNode<T, B>
    for CatDim1Node<T, B>
{
    fn op_name(&self) -> &'static str {
        "cat_dim1_chunks"
    }

    fn output_grad(&self) -> &Arc<GradBuffer<T, B>> {
        &self.output_grad
    }

    fn inputs(&self) -> &[Var<T, B>] {
        &self.inputs
    }

    fn backward(
        &self,
        grad_out: &Tensor<T, B>,
        input_grads: &[Option<Arc<GradBuffer<T, B>>>],
    ) -> Result<(), B::Error> {
        let backend = B::default();
        let mut offset = 0usize;
        for (len, maybe_g) in self.lengths.iter().zip(input_grads.iter()) {
            let end = offset + *len;
            if let Some(ref g) = maybe_g {
                let slice = grad_out.slice(&[(0, self.bh), (offset, end), (0, self.d)]);
                let contig = compact_tensor(&slice, &backend)?;
                coeus_ops::add_assign(g.write(), &contig, &backend)?;
            }
            offset = end;
        }
        Ok(())
    }
}

/// Concatenate rank-3 chunk outputs `[bh, L_i, d]` along axis 1 with full
/// backend-generic autograd support.
fn cat_dim1_tracked<T, B>(chunks: &[Var<T, B>], _backend: &B) -> Result<Var<T, B>, B::Error>
where
    T: Scalar,
    B: coeus_ops::BackendOps<T> + coeus_ops::CatOps<T> + Default,
    B::Error: From<coeus_core::BackendError>,
{
    if chunks.len() == 1 {
        return Ok(chunks[0].clone());
    }
    let bh = chunks[0].tensor.shape()[0];
    let d = chunks[0].tensor.shape()[2];
    let lengths: Vec<usize> = chunks.iter().map(|c| c.tensor.shape()[1]).collect();
    let refs: Vec<&Tensor<T, B>> = chunks.iter().map(|c| &c.tensor).collect();
    let out_tensor = coeus_ops::cat_on_device(&refs, 1)?;
    let requires_grad =
        coeus_autograd::is_grad_enabled() && chunks.iter().any(|v| v.grad.is_some());
    if !requires_grad {
        return Var::new(out_tensor, false);
    }
    let output_grad = Arc::new(GradBuffer::lazy(out_tensor.shape_cloned()));
    let node = CatDim1Node {
        output_grad: Arc::clone(&output_grad),
        inputs: chunks.to_vec(),
        bh,
        d,
        lengths,
    };
    Ok(Var::with_creator(
        out_tensor,
        Some(output_grad),
        Arc::new(node),
    ))
}

/// Compact a non-contiguous view on-device via unit multiply (or CPU copy).
fn compact_tensor<T: Scalar, B: coeus_ops::BackendOps<T> + Default>(
    t: &Tensor<T, B>,
    backend: &B,
) -> Result<Tensor<T, B>, B::Error> {
    use coeus_core::Storage;
    if t.is_contiguous() {
        return Ok(t.clone());
    }
    if t.storage().try_as_slice().is_none()
        && (1..=8).contains(&t.ndim())
        && !t.shape().contains(&0)
    {
        let one = Tensor::full_on([1], T::ONE, backend)?;
        coeus_ops::mul(t, &one, backend)
    } else {
        t.to_contiguous_on(backend)
    }
}

/// Build constant `[bh, len, len]` triangular / identity helper tensors for
/// chunkwise-parallel linear attention and WY inversion.
struct ChunkMasks<T: Scalar, B: coeus_ops::BackendOps<T> + Default> {
    causal: Var<T, B>,
    strict_lower: Var<T, B>,
    eye: Var<T, B>,
}

impl<T: Float + FloatElement, B: coeus_ops::BackendOps<T> + Default> ChunkMasks<T, B> {
    fn build(bh: usize, len: usize, backend: &B) -> Result<Self, B::Error> {
        let mut causal_vals = vec![T::ZERO; bh * len * len];
        let mut strict_vals = vec![T::ZERO; bh * len * len];
        let mut eye_vals = vec![T::ZERO; bh * len * len];
        for b in 0..bh {
            let base = b * len * len;
            for i in 0..len {
                eye_vals[base + i * len + i] = T::ONE;
                for j in 0..=i {
                    causal_vals[base + i * len + j] = T::ONE;
                    if j < i {
                        strict_vals[base + i * len + j] = T::ONE;
                    }
                }
            }
        }
        let causal = Var::new(
            Tensor::from_slice_on([bh, len, len], &causal_vals, backend)?,
            false,
        )?;
        let strict_lower = Var::new(
            Tensor::from_slice_on([bh, len, len], &strict_vals, backend)?,
            false,
        )?;
        let eye = Var::new(
            Tensor::from_slice_on([bh, len, len], &eye_vals, backend)?,
            false,
        )?;
        Ok(Self {
            causal,
            strict_lower,
            eye,
        })
    }
}

/// Overflow-free L2 normalization along the trailing axis of a rank-3 `[bh, seq, d]`
/// variable using strictly backend-generic autograd ops.
fn l2_normalize_last_dim<T, B>(x: &Var<T, B>, eps: f64, backend: &B) -> Result<Var<T, B>, B::Error>
where
    T: Float + FloatElement,
    B: coeus_ops::BackendOps<T> + Default,
{
    let sq = coeus_autograd::mul(x, x)?;
    let sum_sq = coeus_autograd::sum_axis(&sq, 2)?;
    let eps_var = Var::new(
        Tensor::full_on([1], <T as FloatElement>::from_f64(eps), backend)?,
        false,
    )?;
    let norm = coeus_autograd::sqrt(&coeus_autograd::add(&sum_sq, &eps_var)?)?;
    coeus_autograd::div(x, &norm)
}

/// Exact inverse `(I + A)^{-1}` for a strictly lower-triangular `[bh, L, L]`
/// matrix `A` via the nilpotent Euler product:
///
/// ```text
/// (I + A)^{-1} = (I - A) (I + A^2) (I + A^4) ... (I + A^{2^k})
/// ```
///
/// Because `A` is strictly lower-triangular of size `L`, `A^L == 0` identically,
/// so the finite product is algebraically exact in `ceil(log2(L))` squarings
/// with zero sequential token loops and full autograd differentiability.
fn invert_unit_lower_tri_euler<T, B>(
    a: &Var<T, B>,
    eye: &Var<T, B>,
    len: usize,
) -> Result<Var<T, B>, B::Error>
where
    T: Float + FloatElement,
    B: coeus_ops::BackendOps<T> + Default,
{
    let mut inv = coeus_autograd::sub(eye, a)?;
    if len <= 2 {
        return Ok(inv);
    }
    let mut power = coeus_autograd::matmul(a, a)?;
    let mut degree = 2usize;
    while degree < len {
        let factor = coeus_autograd::add(eye, &power)?;
        inv = coeus_autograd::matmul(&inv, &factor)?;
        degree = degree.saturating_mul(2);
        if degree < len {
            power = coeus_autograd::matmul(&power, &power)?;
        }
    }
    Ok(inv)
}

/// Gated Linear Attention (GLA) layer with scalar-per-head log-decay gates,
/// optional output RMSNorm + SiLU gate, exact $O(1)$ recurrent decode, and
/// overflow-free chunkwise-parallel forward/backward.
#[derive(Clone)]
pub struct GatedLinearAttention<
    T: Float + FloatElement,
    B: coeus_ops::BackendOps<T> + Default = MoiraiBackend,
> {
    /// Query projection (`d_model -> n_heads * d_k`).
    pub q_proj: Linear<T, B>,
    /// Key projection (`d_model -> n_heads * d_k`).
    pub k_proj: Linear<T, B>,
    /// Value projection (`d_model -> n_heads * d_v`).
    pub v_proj: Linear<T, B>,
    /// Per-head log-decay pre-activation projection (`d_model -> n_heads`).
    pub g_proj: Linear<T, B>,
    /// SiLU output gate projection (`d_model -> n_heads * d_v`).
    pub out_gate_proj: Linear<T, B>,
    /// Output projection (`n_heads * d_v -> d_model`).
    pub o_proj: Linear<T, B>,
    /// Per-head output RMSNorm (`[d_v]`).
    pub out_norm: RMSNorm<T, B>,
    /// Model hidden width.
    pub d_model: usize,
    /// Number of linear-attention heads.
    pub n_heads: usize,
    /// Per-head key/query dimension.
    pub d_k: usize,
    /// Per-head value dimension.
    pub d_v: usize,
    /// Chunk size for chunkwise-parallel execution.
    pub chunk_size: usize,
    /// Attention scale `1 / sqrt(d_k)`.
    scale: T,
}

impl<T: Float + FloatElement + coeus_cpu::RealScalar, B: coeus_ops::BackendOps<T> + Default>
    GatedLinearAttention<T, B>
{
    /// Construct a new [`GatedLinearAttention`] layer.
    ///
    /// # Errors
    ///
    /// Returns [`InitializationError`] if any dimension is zero or backend init fails.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        d_model: usize,
        n_heads: usize,
        d_k: usize,
        d_v: usize,
        chunk_size: usize,
        rms_norm_eps: f64,
        seed: u64,
    ) -> Result<Self, InitializationError<B::Error>>
    where
        B: coeus_ops::RandomInitOps<T>,
    {
        if d_model == 0 || n_heads == 0 || d_k == 0 || d_v == 0 || chunk_size == 0 {
            return Err(InitializationError::InvalidHeadConfiguration {
                d_model,
                heads: n_heads,
            });
        }
        let qk_dim = n_heads * d_k;
        let v_dim = n_heads * d_v;
        let scale = <T as FloatElement>::from_f64(1.0 / (d_k as f64).sqrt());
        Ok(Self {
            q_proj: Linear::with_seed(d_model, qk_dim, false, seed)?,
            k_proj: Linear::with_seed(d_model, qk_dim, false, seed.wrapping_add(1))?,
            v_proj: Linear::with_seed(d_model, v_dim, false, seed.wrapping_add(2))?,
            g_proj: Linear::with_seed(d_model, n_heads, true, seed.wrapping_add(3))?,
            out_gate_proj: Linear::with_seed(d_model, v_dim, false, seed.wrapping_add(4))?,
            o_proj: Linear::with_seed(v_dim, d_model, false, seed.wrapping_add(5))?,
            out_norm: RMSNorm::new(d_v, rms_norm_eps)?,
            d_model,
            n_heads,
            d_k,
            d_v,
            chunk_size,
            scale,
        })
    }

    #[allow(clippy::type_complexity)]
    fn project_inputs(
        &self,
        x: &Var<T, B>,
        backend: &B,
    ) -> Result<(Var<T, B>, Var<T, B>, Var<T, B>, Var<T, B>, Var<T, B>), ModuleError<B::Error>>
    {
        let shape = x.tensor.shape();
        if shape.len() != 3 {
            return Err(ModuleError::InvalidRank {
                module: "GatedLinearAttention",
                expected: "3",
                actual: shape.len(),
            });
        }
        let batch = shape[0];
        let seq = shape[1];
        let bh = batch * self.n_heads;

        let q = coeus_autograd::reshape(
            &self.q_proj.forward(x)?,
            [batch, seq, self.n_heads, self.d_k],
        )?;
        let k = coeus_autograd::reshape(
            &self.k_proj.forward(x)?,
            [batch, seq, self.n_heads, self.d_k],
        )?;
        let v = coeus_autograd::reshape(
            &self.v_proj.forward(x)?,
            [batch, seq, self.n_heads, self.d_v],
        )?;
        let g_raw =
            coeus_autograd::reshape(&self.g_proj.forward(x)?, [batch, seq, self.n_heads, 1])?;

        // Strictly non-positive log-decay gate `g_t = -softplus(g_raw) <= 0`.
        let g_neg = coeus_autograd::neg(&coeus_autograd::softplus(&g_raw)?)?;

        let scale_var = Var::new(Tensor::full_on([1], self.scale, backend)?, false)?;
        let q_h = coeus_autograd::mul(
            &coeus_autograd::reshape(
                &coeus_autograd::permute(&q, &[0, 2, 1, 3])?,
                [bh, seq, self.d_k],
            )?,
            &scale_var,
        )?;
        let k_h = coeus_autograd::reshape(
            &coeus_autograd::permute(&k, &[0, 2, 1, 3])?,
            [bh, seq, self.d_k],
        )?;
        let v_h = coeus_autograd::reshape(
            &coeus_autograd::permute(&v, &[0, 2, 1, 3])?,
            [bh, seq, self.d_v],
        )?;
        let g_h = coeus_autograd::reshape(
            &coeus_autograd::permute(&g_neg, &[0, 2, 1, 3])?,
            [bh, seq, 1],
        )?;
        let out_gate = coeus_autograd::silu(&self.out_gate_proj.forward(x)?)?;
        Ok((q_h, k_h, v_h, g_h, out_gate))
    }

    fn finalize_output(
        &self,
        out_flat_bh: &Var<T, B>,
        out_gate: &Var<T, B>,
        batch: usize,
        seq: usize,
    ) -> Result<Var<T, B>, ModuleError<B::Error>> {
        let o_norm = self.out_norm.forward(out_flat_bh)?;
        let o_4d = coeus_autograd::reshape(&o_norm, [batch, self.n_heads, seq, self.d_v])?;
        let o_perm = coeus_autograd::permute(&o_4d, &[0, 2, 1, 3])?;
        let o_merged = coeus_autograd::reshape(&o_perm, [batch, seq, self.n_heads * self.d_v])?;
        let gated = coeus_autograd::mul(&o_merged, out_gate)?;
        self.o_proj.forward(&gated)
    }

    /// Exact step-by-step recurrent forward pass (`O(1)` memory, `O(N)` compute).
    ///
    /// # Errors
    ///
    /// Returns [`ModuleError`] on invalid rank or backend failure.
    pub fn forward_recurrent(
        &self,
        x: &Var<T, B>,
        state: Option<&mut RecurrentState<T, B>>,
    ) -> Result<Var<T, B>, ModuleError<B::Error>>
    where
        B: coeus_ops::CatOps<T>,
        B::Error: From<coeus_core::BackendError>,
    {
        let backend = B::default();
        let batch = x.tensor.shape()[0];
        let seq = x.tensor.shape()[1];
        let bh = batch * self.n_heads;
        let (q_h, k_h, v_h, g_h, out_gate) = self.project_inputs(x, &backend)?;

        let init_tensor = match &state {
            Some(st) => st.get_or_zero(bh, self.d_v, self.d_k, &backend)?,
            None => Tensor::zeros_on([bh, self.d_v, self.d_k], &backend)?,
        };
        let mut s = Var::new(init_tensor, false)?;
        let mut outs = Vec::with_capacity(seq);

        for t in 0..seq {
            let qt = coeus_autograd::slice(&q_h, &[(0, bh), (t, t + 1), (0, self.d_k)])?;
            let kt = coeus_autograd::slice(&k_h, &[(0, bh), (t, t + 1), (0, self.d_k)])?;
            let vt = coeus_autograd::slice(&v_h, &[(0, bh), (t, t + 1), (0, self.d_v)])?;
            let gt = coeus_autograd::slice(&g_h, &[(0, bh), (t, t + 1), (0, 1)])?;

            let alpha = coeus_autograd::exp(&gt)?; // [bh, 1, 1]
            let s_decayed = coeus_autograd::mul(&s, &alpha)?;
            let kv = coeus_autograd::matmul(&coeus_autograd::permute(&vt, &[0, 2, 1])?, &kt)?;
            s = coeus_autograd::add(&s_decayed, &kv)?;
            let ot = coeus_autograd::matmul(&qt, &coeus_autograd::permute(&s, &[0, 2, 1])?)?;
            outs.push(ot);
        }

        if let Some(st) = state {
            st.state = Some(s.tensor);
            st.advance(seq);
        }
        let out_all = cat_dim1_tracked(&outs, &backend)?;
        self.finalize_output(&out_all, &out_gate, batch, seq)
    }

    /// Exact overflow-free chunkwise-parallel forward pass (`O(N)` compute and
    /// constant cross-chunk state memory, matching [`Self::forward_recurrent`]).
    ///
    /// # Errors
    ///
    /// Returns [`ModuleError`] on invalid rank or backend failure.
    pub fn forward_chunkwise(
        &self,
        x: &Var<T, B>,
        state: Option<&mut RecurrentState<T, B>>,
    ) -> Result<Var<T, B>, ModuleError<B::Error>>
    where
        B: coeus_ops::CatOps<T>,
        B::Error: From<coeus_core::BackendError>,
    {
        let backend = B::default();
        let batch = x.tensor.shape()[0];
        let seq = x.tensor.shape()[1];
        let bh = batch * self.n_heads;
        let (q_h, k_h, v_h, g_h, out_gate) = self.project_inputs(x, &backend)?;

        let init_tensor = match &state {
            Some(st) => st.get_or_zero(bh, self.d_v, self.d_k, &backend)?,
            None => Tensor::zeros_on([bh, self.d_v, self.d_k], &backend)?,
        };
        let mut s = Var::new(init_tensor, false)?;
        let c = self.chunk_size.max(1);
        let full_masks = if seq >= c {
            Some(ChunkMasks::<T, B>::build(bh, c, &backend)?)
        } else {
            None
        };
        let mut outs = Vec::with_capacity(seq.div_ceil(c));
        let mut start = 0usize;
        while start < seq {
            let end = (start + c).min(seq);
            let len = end - start;
            let owned_masks;
            let masks = if len == c {
                full_masks
                    .as_ref()
                    .expect("invariant: len == c implies full_masks is Some")
            } else {
                owned_masks = ChunkMasks::<T, B>::build(bh, len, &backend)?;
                &owned_masks
            };

            let qc = coeus_autograd::slice(&q_h, &[(0, bh), (start, end), (0, self.d_k)])?;
            let kc = coeus_autograd::slice(&k_h, &[(0, bh), (start, end), (0, self.d_k)])?;
            let vc = coeus_autograd::slice(&v_h, &[(0, bh), (start, end), (0, self.d_v)])?;
            let gc = coeus_autograd::slice(&g_h, &[(0, bh), (start, end), (0, 1)])?;

            let gamma = coeus_autograd::matmul(&masks.causal, &gc)?; // [bh, len, 1] <= 0
            let gamma_t = coeus_autograd::permute(&gamma, &[0, 2, 1])?;
            let gamma_diff = coeus_autograd::sub(&gamma, &gamma_t)?;
            let masked_diff = coeus_autograd::mul(&gamma_diff, &masks.causal)?;
            let decay_causal =
                coeus_autograd::mul(&coeus_autograd::exp(&masked_diff)?, &masks.causal)?;

            let exp_gamma = coeus_autograd::exp(&gamma)?;
            let s_t = coeus_autograd::permute(&s, &[0, 2, 1])?;
            let o_inter = coeus_autograd::mul(&exp_gamma, &coeus_autograd::matmul(&qc, &s_t)?)?;

            let qk = coeus_autograd::matmul(&qc, &coeus_autograd::permute(&kc, &[0, 2, 1])?)?;
            let o_intra = coeus_autograd::matmul(&coeus_autograd::mul(&decay_causal, &qk)?, &vc)?;
            outs.push(coeus_autograd::add(&o_inter, &o_intra)?);

            let gamma_last = coeus_autograd::slice(&gamma, &[(0, bh), (len - 1, len), (0, 1)])?;
            let state_decay = coeus_autograd::exp(&gamma_last)?;
            let key_decay = coeus_autograd::exp(&coeus_autograd::sub(&gamma_last, &gamma)?)?;
            let v_dec = coeus_autograd::mul(&vc, &key_decay)?;
            let s_upd = coeus_autograd::matmul(&coeus_autograd::permute(&v_dec, &[0, 2, 1])?, &kc)?;
            s = coeus_autograd::add(&coeus_autograd::mul(&s, &state_decay)?, &s_upd)?;

            start = end;
        }

        if let Some(st) = state {
            st.state = Some(s.tensor);
            st.advance(seq);
        }
        let out_all = cat_dim1_tracked(&outs, &backend)?;
        self.finalize_output(&out_all, &out_gate, batch, seq)
    }

    /// Collect all trainable parameters of this GLA block.
    #[must_use]
    pub fn parameters(&self) -> Vec<Var<T, B>> {
        let mut p = self.q_proj.parameters();
        p.extend(self.k_proj.parameters());
        p.extend(self.v_proj.parameters());
        p.extend(self.g_proj.parameters());
        p.extend(self.out_gate_proj.parameters());
        p.extend(self.o_proj.parameters());
        p.extend(self.out_norm.parameters());
        p
    }

    /// Collect named trainable parameters of this GLA block.
    #[must_use]
    pub fn named_parameters(&self) -> Vec<coeus_autograd::Parameter<T, B>> {
        let mut p = prefixed_parameters("q_proj", &self.q_proj);
        p.extend(prefixed_parameters("k_proj", &self.k_proj));
        p.extend(prefixed_parameters("v_proj", &self.v_proj));
        p.extend(prefixed_parameters("g_proj", &self.g_proj));
        p.extend(prefixed_parameters("out_gate_proj", &self.out_gate_proj));
        p.extend(prefixed_parameters("o_proj", &self.o_proj));
        p.extend(prefixed_parameters("out_norm", &self.out_norm));
        p
    }

    /// Write optimizer-updated parameters back into this GLA block.
    pub fn load_parameters(&mut self, params: &[Var<T, B>]) {
        let mut cursor = 0;
        macro_rules! load_sub {
            ($m:expr) => {{
                let n = $m.parameters().len();
                $m.load_parameters(&params[cursor..cursor + n]);
                cursor += n;
            }};
        }
        load_sub!(self.q_proj);
        load_sub!(self.k_proj);
        load_sub!(self.v_proj);
        load_sub!(self.g_proj);
        load_sub!(self.out_gate_proj);
        load_sub!(self.o_proj);
        load_sub!(self.out_norm);
        let _ = cursor;
    }
}

/// Gated DeltaNet (GDN) sequence-mixing layer:
///
/// ```text
/// S_t = alpha_t * S_{t-1} + beta_t * (v_t - alpha_t * S_{t-1} k_t) k_t^T
/// o_t = S_t q_t
/// y_t = o_proj(RMSNorm(o_t) * silu(out_gate_proj(x_t)))
/// ```
///
/// Uses L2-normalized `q, k`, scalar-per-head decay `alpha_t = exp(-softplus(a_t))`
/// in `(0, 1]`, write strength `beta_t = sigmoid(b_t)` in `(0, 1)`, exact $O(1)$
/// recurrent decode, and exact overflow-free chunkwise-parallel WY training.
#[derive(Clone)]
pub struct GatedDeltaNet<
    T: Float + FloatElement,
    B: coeus_ops::BackendOps<T> + Default = MoiraiBackend,
> {
    /// Query projection (`d_model -> n_heads * d_k`).
    pub q_proj: Linear<T, B>,
    /// Key projection (`d_model -> n_heads * d_k`).
    pub k_proj: Linear<T, B>,
    /// Value projection (`d_model -> n_heads * d_v`).
    pub v_proj: Linear<T, B>,
    /// Decay gate pre-activation projection (`d_model -> n_heads`).
    pub a_proj: Linear<T, B>,
    /// Write-strength gate pre-activation projection (`d_model -> n_heads`).
    pub b_proj: Linear<T, B>,
    /// Output SiLU gate projection (`d_model -> n_heads * d_v`).
    pub out_gate_proj: Linear<T, B>,
    /// Output projection (`n_heads * d_v -> d_model`).
    pub o_proj: Linear<T, B>,
    /// Per-head output RMSNorm (`[d_v]`).
    pub out_norm: RMSNorm<T, B>,
    /// Model hidden width.
    pub d_model: usize,
    /// Number of delta-rule heads.
    pub n_heads: usize,
    /// Per-head key/query dimension.
    pub d_k: usize,
    /// Per-head value dimension.
    pub d_v: usize,
    /// Chunk size for chunkwise-parallel WY execution.
    pub chunk_size: usize,
    /// Epsilon used for L2 normalization of `q` and `k`.
    l2_eps: f64,
    /// Query scale `1 / sqrt(d_k)`.
    scale: T,
}

impl<T: Float + FloatElement + coeus_cpu::RealScalar, B: coeus_ops::BackendOps<T> + Default>
    GatedDeltaNet<T, B>
{
    /// Construct a new [`GatedDeltaNet`] layer.
    ///
    /// # Errors
    ///
    /// Returns [`InitializationError`] if any dimension is zero or backend init fails.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        d_model: usize,
        n_heads: usize,
        d_k: usize,
        d_v: usize,
        chunk_size: usize,
        rms_norm_eps: f64,
        seed: u64,
    ) -> Result<Self, InitializationError<B::Error>>
    where
        B: coeus_ops::RandomInitOps<T>,
    {
        if d_model == 0 || n_heads == 0 || d_k == 0 || d_v == 0 || chunk_size == 0 {
            return Err(InitializationError::InvalidHeadConfiguration {
                d_model,
                heads: n_heads,
            });
        }
        let qk_dim = n_heads * d_k;
        let v_dim = n_heads * d_v;
        let l2_eps = if std::mem::size_of::<T>() <= 2 {
            1e-4
        } else {
            1e-6
        };
        let scale = <T as FloatElement>::from_f64(1.0 / (d_k as f64).sqrt());
        Ok(Self {
            q_proj: Linear::with_seed(d_model, qk_dim, false, seed)?,
            k_proj: Linear::with_seed(d_model, qk_dim, false, seed.wrapping_add(1))?,
            v_proj: Linear::with_seed(d_model, v_dim, false, seed.wrapping_add(2))?,
            a_proj: Linear::with_seed(d_model, n_heads, true, seed.wrapping_add(3))?,
            b_proj: Linear::with_seed(d_model, n_heads, true, seed.wrapping_add(4))?,
            out_gate_proj: Linear::with_seed(d_model, v_dim, false, seed.wrapping_add(5))?,
            o_proj: Linear::with_seed(v_dim, d_model, false, seed.wrapping_add(6))?,
            out_norm: RMSNorm::new(d_v, rms_norm_eps)?,
            d_model,
            n_heads,
            d_k,
            d_v,
            chunk_size,
            l2_eps,
            scale,
        })
    }

    #[allow(clippy::type_complexity)]
    fn project_inputs(
        &self,
        x: &Var<T, B>,
        backend: &B,
    ) -> Result<
        (
            Var<T, B>,
            Var<T, B>,
            Var<T, B>,
            Var<T, B>,
            Var<T, B>,
            Var<T, B>,
        ),
        ModuleError<B::Error>,
    > {
        let shape = x.tensor.shape();
        if shape.len() != 3 {
            return Err(ModuleError::InvalidRank {
                module: "GatedDeltaNet",
                expected: "3",
                actual: shape.len(),
            });
        }
        let batch = shape[0];
        let seq = shape[1];
        let bh = batch * self.n_heads;

        let q = coeus_autograd::reshape(
            &self.q_proj.forward(x)?,
            [batch, seq, self.n_heads, self.d_k],
        )?;
        let k = coeus_autograd::reshape(
            &self.k_proj.forward(x)?,
            [batch, seq, self.n_heads, self.d_k],
        )?;
        let v = coeus_autograd::reshape(
            &self.v_proj.forward(x)?,
            [batch, seq, self.n_heads, self.d_v],
        )?;
        let a_raw =
            coeus_autograd::reshape(&self.a_proj.forward(x)?, [batch, seq, self.n_heads, 1])?;
        let b_raw =
            coeus_autograd::reshape(&self.b_proj.forward(x)?, [batch, seq, self.n_heads, 1])?;

        // `g = -softplus(a) <= 0` so `alpha = exp(g) in (0, 1]`.
        let g_neg = coeus_autograd::neg(&coeus_autograd::softplus(&a_raw)?)?;
        let beta = coeus_autograd::sigmoid(&b_raw)?;

        let q_flat = coeus_autograd::reshape(
            &coeus_autograd::permute(&q, &[0, 2, 1, 3])?,
            [bh, seq, self.d_k],
        )?;
        let k_flat = coeus_autograd::reshape(
            &coeus_autograd::permute(&k, &[0, 2, 1, 3])?,
            [bh, seq, self.d_k],
        )?;
        let scale_var = Var::new(Tensor::full_on([1], self.scale, backend)?, false)?;
        let q_norm = coeus_autograd::mul(
            &l2_normalize_last_dim(&q_flat, self.l2_eps, backend)?,
            &scale_var,
        )?;
        let k_norm = l2_normalize_last_dim(&k_flat, self.l2_eps, backend)?;
        let v_h = coeus_autograd::reshape(
            &coeus_autograd::permute(&v, &[0, 2, 1, 3])?,
            [bh, seq, self.d_v],
        )?;
        let g_h = coeus_autograd::reshape(
            &coeus_autograd::permute(&g_neg, &[0, 2, 1, 3])?,
            [bh, seq, 1],
        )?;
        let beta_h = coeus_autograd::reshape(
            &coeus_autograd::permute(&beta, &[0, 2, 1, 3])?,
            [bh, seq, 1],
        )?;
        let out_gate = coeus_autograd::silu(&self.out_gate_proj.forward(x)?)?;
        Ok((q_norm, k_norm, v_h, g_h, beta_h, out_gate))
    }

    fn finalize_output(
        &self,
        out_flat_bh: &Var<T, B>,
        out_gate: &Var<T, B>,
        batch: usize,
        seq: usize,
    ) -> Result<Var<T, B>, ModuleError<B::Error>> {
        let o_norm = self.out_norm.forward(out_flat_bh)?;
        let o_4d = coeus_autograd::reshape(&o_norm, [batch, self.n_heads, seq, self.d_v])?;
        let o_perm = coeus_autograd::permute(&o_4d, &[0, 2, 1, 3])?;
        let o_merged = coeus_autograd::reshape(&o_perm, [batch, seq, self.n_heads * self.d_v])?;
        let gated = coeus_autograd::mul(&o_merged, out_gate)?;
        self.o_proj.forward(&gated)
    }

    /// Exact step-by-step recurrent forward pass (`O(1)` memory, `O(N)` compute).
    ///
    /// # Errors
    ///
    /// Returns [`ModuleError`] on invalid rank or backend failure.
    pub fn forward_recurrent(
        &self,
        x: &Var<T, B>,
        state: Option<&mut RecurrentState<T, B>>,
    ) -> Result<Var<T, B>, ModuleError<B::Error>>
    where
        B: coeus_ops::CatOps<T>,
        B::Error: From<coeus_core::BackendError>,
    {
        let backend = B::default();
        let batch = x.tensor.shape()[0];
        let seq = x.tensor.shape()[1];
        let bh = batch * self.n_heads;
        let (q_h, k_h, v_h, g_h, beta_h, out_gate) = self.project_inputs(x, &backend)?;

        let init_tensor = match &state {
            Some(st) => st.get_or_zero(bh, self.d_v, self.d_k, &backend)?,
            None => Tensor::zeros_on([bh, self.d_v, self.d_k], &backend)?,
        };
        let mut s = Var::new(init_tensor, false)?;
        let mut outs = Vec::with_capacity(seq);

        for t in 0..seq {
            let qt = coeus_autograd::slice(&q_h, &[(0, bh), (t, t + 1), (0, self.d_k)])?;
            let kt = coeus_autograd::slice(&k_h, &[(0, bh), (t, t + 1), (0, self.d_k)])?;
            let vt = coeus_autograd::slice(&v_h, &[(0, bh), (t, t + 1), (0, self.d_v)])?;
            let gt = coeus_autograd::slice(&g_h, &[(0, bh), (t, t + 1), (0, 1)])?;
            let bt = coeus_autograd::slice(&beta_h, &[(0, bh), (t, t + 1), (0, 1)])?;

            let alpha = coeus_autograd::exp(&gt)?; // [bh, 1, 1]
            let s_dec = coeus_autograd::mul(&s, &alpha)?;
            // `pred = (alpha * S_{t-1} k_t)^T` -> shape [bh, 1, d_v].
            let pred = coeus_autograd::matmul(&kt, &coeus_autograd::permute(&s_dec, &[0, 2, 1])?)?;
            let delta = coeus_autograd::mul(&bt, &coeus_autograd::sub(&vt, &pred)?)?;
            let update =
                coeus_autograd::matmul(&coeus_autograd::permute(&delta, &[0, 2, 1])?, &kt)?;
            s = coeus_autograd::add(&s_dec, &update)?;
            let ot = coeus_autograd::matmul(&qt, &coeus_autograd::permute(&s, &[0, 2, 1])?)?;
            outs.push(ot);
        }

        if let Some(st) = state {
            st.state = Some(s.tensor);
            st.advance(seq);
        }
        let out_all = cat_dim1_tracked(&outs, &backend)?;
        self.finalize_output(&out_all, &out_gate, batch, seq)
    }

    /// Exact overflow-free chunkwise-parallel WY forward pass (`O(N)` compute,
    /// constant cross-chunk state memory, mathematically identical to
    /// [`Self::forward_recurrent`]).
    ///
    /// # Errors
    ///
    /// Returns [`ModuleError`] on invalid rank or backend failure.
    pub fn forward_chunkwise(
        &self,
        x: &Var<T, B>,
        state: Option<&mut RecurrentState<T, B>>,
    ) -> Result<Var<T, B>, ModuleError<B::Error>>
    where
        B: coeus_ops::CatOps<T>,
        B::Error: From<coeus_core::BackendError>,
    {
        let backend = B::default();
        let batch = x.tensor.shape()[0];
        let seq = x.tensor.shape()[1];
        let bh = batch * self.n_heads;
        let (q_h, k_h, v_h, g_h, beta_h, out_gate) = self.project_inputs(x, &backend)?;

        let init_tensor = match &state {
            Some(st) => st.get_or_zero(bh, self.d_v, self.d_k, &backend)?,
            None => Tensor::zeros_on([bh, self.d_v, self.d_k], &backend)?,
        };
        let mut s = Var::new(init_tensor, false)?;
        let c = self.chunk_size.max(1);
        let full_masks = if seq >= c {
            Some(ChunkMasks::<T, B>::build(bh, c, &backend)?)
        } else {
            None
        };
        let mut outs = Vec::with_capacity(seq.div_ceil(c));
        let mut start = 0usize;
        while start < seq {
            let end = (start + c).min(seq);
            let len = end - start;
            let owned_masks;
            let masks = if len == c {
                full_masks
                    .as_ref()
                    .expect("invariant: len == c implies full_masks is Some")
            } else {
                owned_masks = ChunkMasks::<T, B>::build(bh, len, &backend)?;
                &owned_masks
            };

            let qc = coeus_autograd::slice(&q_h, &[(0, bh), (start, end), (0, self.d_k)])?;
            let kc = coeus_autograd::slice(&k_h, &[(0, bh), (start, end), (0, self.d_k)])?;
            let vc = coeus_autograd::slice(&v_h, &[(0, bh), (start, end), (0, self.d_v)])?;
            let gc = coeus_autograd::slice(&g_h, &[(0, bh), (start, end), (0, 1)])?;
            let bc = coeus_autograd::slice(&beta_h, &[(0, bh), (start, end), (0, 1)])?;

            // Cumulative non-positive log-decay: gamma[i] = sum_{s<=i} g[s] <= 0.
            let gamma = coeus_autograd::matmul(&masks.causal, &gc)?;
            let gamma_t = coeus_autograd::permute(&gamma, &[0, 2, 1])?;
            let gamma_diff = coeus_autograd::sub(&gamma, &gamma_t)?;

            // Zero upper triangle BEFORE exp() to eliminate overflow & NaN gradients.
            let masked_strict = coeus_autograd::mul(&gamma_diff, &masks.strict_lower)?;
            let decay_strict =
                coeus_autograd::mul(&coeus_autograd::exp(&masked_strict)?, &masks.strict_lower)?;

            let masked_causal = coeus_autograd::mul(&gamma_diff, &masks.causal)?;
            let decay_causal =
                coeus_autograd::mul(&coeus_autograd::exp(&masked_causal)?, &masks.causal)?;

            let kc_t = coeus_autograd::permute(&kc, &[0, 2, 1])?;
            let kk = coeus_autograd::matmul(&kc, &kc_t)?;
            let a_mat = coeus_autograd::mul(&coeus_autograd::mul(&bc, &decay_strict)?, &kk)?;
            let t_inv = invert_unit_lower_tri_euler(&a_mat, &masks.eye, len)?;

            let exp_gamma = coeus_autograd::exp(&gamma)?;
            let v_tilde = coeus_autograd::mul(&bc, &vc)?;
            let k_tilde = coeus_autograd::mul(&coeus_autograd::mul(&bc, &exp_gamma)?, &kc)?;
            let u = coeus_autograd::matmul(&t_inv, &v_tilde)?;
            let w = coeus_autograd::matmul(&t_inv, &k_tilde)?;

            let s_t = coeus_autograd::permute(&s, &[0, 2, 1])?;
            let delta_v = coeus_autograd::sub(&u, &coeus_autograd::matmul(&w, &s_t)?)?;

            let qk = coeus_autograd::matmul(&qc, &kc_t)?;
            let o_intra =
                coeus_autograd::matmul(&coeus_autograd::mul(&decay_causal, &qk)?, &delta_v)?;
            let o_inter = coeus_autograd::mul(&exp_gamma, &coeus_autograd::matmul(&qc, &s_t)?)?;
            outs.push(coeus_autograd::add(&o_inter, &o_intra)?);

            let gamma_last = coeus_autograd::slice(&gamma, &[(0, bh), (len - 1, len), (0, 1)])?;
            let state_decay = coeus_autograd::exp(&gamma_last)?;
            let key_decay = coeus_autograd::exp(&coeus_autograd::sub(&gamma_last, &gamma)?)?;
            let dv_dec = coeus_autograd::mul(&delta_v, &key_decay)?;
            let s_upd =
                coeus_autograd::matmul(&coeus_autograd::permute(&dv_dec, &[0, 2, 1])?, &kc)?;
            s = coeus_autograd::add(&coeus_autograd::mul(&s, &state_decay)?, &s_upd)?;

            start = end;
        }

        if let Some(st) = state {
            st.state = Some(s.tensor);
            st.advance(seq);
        }
        let out_all = cat_dim1_tracked(&outs, &backend)?;
        self.finalize_output(&out_all, &out_gate, batch, seq)
    }

    /// Collect all trainable parameters of this GDN block.
    #[must_use]
    pub fn parameters(&self) -> Vec<Var<T, B>> {
        let mut p = self.q_proj.parameters();
        p.extend(self.k_proj.parameters());
        p.extend(self.v_proj.parameters());
        p.extend(self.a_proj.parameters());
        p.extend(self.b_proj.parameters());
        p.extend(self.out_gate_proj.parameters());
        p.extend(self.o_proj.parameters());
        p.extend(self.out_norm.parameters());
        p
    }

    /// Collect named trainable parameters of this GDN block.
    #[must_use]
    pub fn named_parameters(&self) -> Vec<coeus_autograd::Parameter<T, B>> {
        let mut p = prefixed_parameters("q_proj", &self.q_proj);
        p.extend(prefixed_parameters("k_proj", &self.k_proj));
        p.extend(prefixed_parameters("v_proj", &self.v_proj));
        p.extend(prefixed_parameters("a_proj", &self.a_proj));
        p.extend(prefixed_parameters("b_proj", &self.b_proj));
        p.extend(prefixed_parameters("out_gate_proj", &self.out_gate_proj));
        p.extend(prefixed_parameters("o_proj", &self.o_proj));
        p.extend(prefixed_parameters("out_norm", &self.out_norm));
        p
    }

    /// Write optimizer-updated parameters back into this GDN block.
    pub fn load_parameters(&mut self, params: &[Var<T, B>]) {
        let mut cursor = 0;
        macro_rules! load_sub {
            ($m:expr) => {{
                let n = $m.parameters().len();
                $m.load_parameters(&params[cursor..cursor + n]);
                cursor += n;
            }};
        }
        load_sub!(self.q_proj);
        load_sub!(self.k_proj);
        load_sub!(self.v_proj);
        load_sub!(self.a_proj);
        load_sub!(self.b_proj);
        load_sub!(self.out_gate_proj);
        load_sub!(self.o_proj);
        load_sub!(self.out_norm);
        let _ = cursor;
    }
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    reason = "unit test assertions surface failures immediately by design"
)]
mod tests {
    use super::*;

    #[test]
    fn gla_chunkwise_matches_recurrent_with_tail_chunk() {
        let backend = MoiraiBackend;
        let gla =
            GatedLinearAttention::<f32, MoiraiBackend>::new(16, 2, 4, 4, 8, 1e-6, 17).unwrap();
        let x_data: Vec<f32> = (0..2 * 21 * 16)
            .map(|i| (((i * 23 + 11) % 89) as f32 - 44.0) * 0.04)
            .collect();
        let x = Var::new(
            Tensor::from_slice_on([2, 21, 16], &x_data, &backend).unwrap(),
            false,
        )
        .unwrap();

        let mut st_rec = RecurrentState::new();
        let mut st_chk = RecurrentState::new();
        let y_rec = gla.forward_recurrent(&x, Some(&mut st_rec)).unwrap();
        let y_chk = gla.forward_chunkwise(&x, Some(&mut st_chk)).unwrap();

        assert_eq!(y_rec.tensor.shape(), &[2, 21, 16]);
        assert_eq!(y_chk.tensor.shape(), &[2, 21, 16]);
        assert_eq!(st_rec.total_seen(), 21);
        assert_eq!(st_chk.total_seen(), 21);

        let max_out_diff = y_rec
            .tensor
            .as_slice()
            .iter()
            .zip(y_chk.tensor.as_slice().iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_out_diff < 1e-4,
            "GLA chunkwise vs recurrent output max_diff={max_out_diff}"
        );

        let max_state_diff = st_rec
            .state
            .as_ref()
            .unwrap()
            .as_slice()
            .iter()
            .zip(st_chk.state.as_ref().unwrap().as_slice().iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_state_diff < 1e-4,
            "GLA chunkwise vs recurrent state max_diff={max_state_diff}"
        );
    }

    #[test]
    fn gdn_chunkwise_matches_recurrent_and_backward_matches_finite_diff() {
        let backend = MoiraiBackend;
        let gdn = GatedDeltaNet::<f32, MoiraiBackend>::new(12, 2, 4, 4, 8, 1e-6, 41).unwrap();
        let x_data: Vec<f32> = (0..2 * 19 * 12)
            .map(|i| (((i * 17 + 7) % 79) as f32 - 39.0) * 0.05)
            .collect();
        let x = Var::new(
            Tensor::from_slice_on([2, 19, 12], &x_data, &backend).unwrap(),
            false,
        )
        .unwrap();

        let mut st_rec = RecurrentState::new();
        let mut st_chk = RecurrentState::new();
        let y_rec = gdn.forward_recurrent(&x, Some(&mut st_rec)).unwrap();
        let y_chk = gdn.forward_chunkwise(&x, Some(&mut st_chk)).unwrap();

        let max_out_diff = y_rec
            .tensor
            .as_slice()
            .iter()
            .zip(y_chk.tensor.as_slice().iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_out_diff < 1e-4,
            "GDN chunkwise vs recurrent output max_diff={max_out_diff}"
        );

        let max_state_diff = st_rec
            .state
            .as_ref()
            .unwrap()
            .as_slice()
            .iter()
            .zip(st_chk.state.as_ref().unwrap().as_slice().iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_state_diff < 1e-4,
            "GDN chunkwise vs recurrent state max_diff={max_state_diff}"
        );

        // Finite-difference gradient check on input `x` (chunkwise WY backward).
        let x_small_data: Vec<f32> = (0..6 * 12)
            .map(|i| (((i * 13 + 3) % 53) as f32 - 26.0) * 0.04)
            .collect();
        let u_data: Vec<f32> = (0..6 * 12)
            .map(|i| (((i * 11 + 5) % 41) as f32 - 20.0) * 0.03)
            .collect();
        let u = Var::new(
            Tensor::from_slice_on([1, 6, 12], &u_data, &backend).unwrap(),
            false,
        )
        .unwrap();
        let x_var = Var::new(
            Tensor::from_slice_on([1, 6, 12], &x_small_data, &backend).unwrap(),
            true,
        )
        .unwrap();
        let y = gdn.forward_chunkwise(&x_var, None).unwrap();
        let loss = coeus_autograd::sum(&coeus_autograd::mul(&y, &u).unwrap()).unwrap();
        loss.backward().unwrap();
        let grad_analytic = x_var.grad().unwrap();

        let eps = 1e-3_f32;
        for idx in [0usize, 7, 19, 35, 52, 71] {
            let mut xp = x_small_data.clone();
            let mut xm = x_small_data.clone();
            xp[idx] += eps;
            xm[idx] -= eps;
            let lp = {
                let _g = coeus_autograd::no_grad_guard();
                let yp = gdn
                    .forward_chunkwise(
                        &Var::new(
                            Tensor::from_slice_on([1, 6, 12], &xp, &backend).unwrap(),
                            false,
                        )
                        .unwrap(),
                        None,
                    )
                    .unwrap();
                coeus_autograd::sum(&coeus_autograd::mul(&yp, &u).unwrap())
                    .unwrap()
                    .tensor
                    .as_slice()[0]
            };
            let lm = {
                let _g = coeus_autograd::no_grad_guard();
                let ym = gdn
                    .forward_chunkwise(
                        &Var::new(
                            Tensor::from_slice_on([1, 6, 12], &xm, &backend).unwrap(),
                            false,
                        )
                        .unwrap(),
                        None,
                    )
                    .unwrap();
                coeus_autograd::sum(&coeus_autograd::mul(&ym, &u).unwrap())
                    .unwrap()
                    .tensor
                    .as_slice()[0]
            };
            let fd = (lp - lm) / (2.0 * eps);
            let an = grad_analytic.as_slice()[idx];
            let err = (an - fd).abs();
            assert!(
                err < 2e-2,
                "GDN finite-diff mismatch at idx={idx}: analytic={an} fd={fd} err={err}"
            );
        }
    }
}
