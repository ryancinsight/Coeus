use crate::linear::Linear;
use crate::module::{prefixed_parameters, Module, ModuleError};
use crate::swiglu::swiglu_activate;
use coeus_autograd::{Parameter, Var};
use coeus_core::{Float, FloatElement, MoiraiBackend};
use coeus_tensor::Tensor;
use tyche_core::{Counter, Seed, SplitMix64 as TycheSplitMix64, UserDomain};

const MOE_UPCYCLE_DOMAIN_TAG: u64 = u64::from_le_bytes(*b"cnnmoe01");
type MoeUpcycleStream = Counter<UserDomain<MOE_UPCYCLE_DOMAIN_TAG>, TycheSplitMix64>;

/// Single bias-free SwiGLU expert (`down_proj(silu(gate_proj(x)) * up_proj(x))`).
#[derive(Clone)]
pub struct SwiGluExpert<
    T: Float + FloatElement,
    B: coeus_ops::BackendOps<T> + Default = MoiraiBackend,
> {
    /// Gate projection `[inter, d_model]`.
    pub gate_proj: Linear<T, B>,
    /// Up projection `[inter, d_model]`.
    pub up_proj: Linear<T, B>,
    /// Down projection `[d_model, inter]`.
    pub down_proj: Linear<T, B>,
}

impl<T: Float + FloatElement + coeus_cpu::RealScalar, B: coeus_ops::BackendOps<T> + Default>
    SwiGluExpert<T, B>
{
    /// Construct a randomly initialized SwiGLU expert.
    ///
    /// # Errors
    ///
    /// Returns [`crate::init::InitializationError`] if initialization fails.
    pub fn new(
        d_model: usize,
        intermediate_size: usize,
        seed: u64,
    ) -> Result<Self, crate::init::InitializationError<B::Error>>
    where
        B: coeus_ops::RandomInitOps<T>,
    {
        Ok(Self {
            gate_proj: Linear::with_seed(d_model, intermediate_size, false, seed)?,
            up_proj: Linear::with_seed(d_model, intermediate_size, false, seed.wrapping_add(1))?,
            down_proj: Linear::with_seed(intermediate_size, d_model, false, seed.wrapping_add(2))?,
        })
    }

    /// Construct a [`SwiGluExpert`] directly from existing projections.
    #[must_use]
    pub fn from_parts(
        gate_proj: Linear<T, B>,
        up_proj: Linear<T, B>,
        down_proj: Linear<T, B>,
    ) -> Self {
        Self {
            gate_proj,
            up_proj,
            down_proj,
        }
    }

    /// Forward pass reusing [`swiglu_activate`].
    ///
    /// # Errors
    ///
    /// Returns [`ModuleError`] on shape mismatch or backend failure.
    pub fn forward(&self, x: &Var<T, B>) -> Result<Var<T, B>, ModuleError<B::Error>> {
        let gate_lin = self.gate_proj.forward(x)?;
        let up = self.up_proj.forward(x)?;
        let fused = swiglu_activate(&gate_lin, &up)?;
        self.down_proj.forward(&fused)
    }

    /// Set `requires_grad` on all weights of this expert.
    ///
    /// # Errors
    ///
    /// Returns an error string if creating gradient buffers fails.
    pub fn set_requires_grad(&mut self, requires_grad: bool) -> Result<(), String> {
        for lin in [&mut self.gate_proj, &mut self.up_proj, &mut self.down_proj] {
            lin.weight =
                Var::new(lin.weight.tensor.clone(), requires_grad).map_err(|e| e.to_string())?;
            if let Some(ref mut b) = lin.bias {
                *b = Var::new(b.tensor.clone(), requires_grad).map_err(|e| e.to_string())?;
            }
        }
        Ok(())
    }

    /// Collect all trainable parameters of this expert.
    #[must_use]
    pub fn parameters(&self) -> Vec<Var<T, B>> {
        let mut p = self.gate_proj.parameters();
        p.extend(self.up_proj.parameters());
        p.extend(self.down_proj.parameters());
        p
    }

    /// Collect named trainable parameters with `prefix`.
    #[must_use]
    pub fn named_parameters(&self, prefix: &str) -> Vec<Parameter<T, B>> {
        let mut p = prefixed_parameters(&format!("{prefix}.gate_proj"), &self.gate_proj);
        p.extend(prefixed_parameters(
            &format!("{prefix}.up_proj"),
            &self.up_proj,
        ));
        p.extend(prefixed_parameters(
            &format!("{prefix}.down_proj"),
            &self.down_proj,
        ));
        p
    }

    /// Collect mutable references to trainable [`Var`]s in canonical order.
    pub fn push_trainable_vars_mut<'a>(&'a mut self, out: &mut Vec<&'a mut Var<T, B>>) {
        for lin in [&mut self.gate_proj, &mut self.up_proj, &mut self.down_proj] {
            out.push(&mut lin.weight);
            if let Some(ref mut b) = lin.bias {
                out.push(b);
            }
        }
    }

    /// Write updated parameters back into this expert.
    pub fn load_parameters(&mut self, params: &[Var<T, B>]) {
        let mut cursor = 0usize;
        for lin in [&mut self.gate_proj, &mut self.up_proj, &mut self.down_proj] {
            let n = lin.parameters().len();
            lin.load_parameters(&params[cursor..cursor + n]);
            cursor += n;
        }
    }

    /// Total scalar parameter count inside this expert.
    #[must_use]
    pub fn numel(&self) -> usize {
        self.gate_proj.weight.tensor.numel()
            + self.gate_proj.bias.as_ref().map_or(0, |b| b.tensor.numel())
            + self.up_proj.weight.tensor.numel()
            + self.up_proj.bias.as_ref().map_or(0, |b| b.tensor.numel())
            + self.down_proj.weight.tensor.numel()
            + self.down_proj.bias.as_ref().map_or(0, |b| b.tensor.numel())
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn slice_expert_from_dense<T, B>(
    gate_w: &[f64],
    up_w: &[f64],
    down_w: &[f64],
    d_model: usize,
    src_inter: usize,
    dst_inter: usize,
    start_row: usize,
    perturb_scale: f64,
    seed: u64,
    backend: &B,
) -> Result<SwiGluExpert<T, B>, String>
where
    T: Float + FloatElement + coeus_cpu::RealScalar,
    B: coeus_ops::BackendOps<T> + Default,
{
    let mut g_vals = Vec::with_capacity(dst_inter * d_model);
    let mut u_vals = Vec::with_capacity(dst_inter * d_model);
    let mut d_vals = vec![T::ZERO; d_model * dst_inter];
    let tyche_seed = Seed::new(seed);
    let mut draw = 0_u64;
    let mut next_jitter = || -> f64 {
        if perturb_scale <= 0.0 {
            return 0.0;
        }
        let d_idx = draw;
        draw = draw.wrapping_add(1);
        let u = MoeUpcycleStream::unit::<f64>(tyche_seed, 0, d_idx) * 2.0 - 1.0;
        u * perturb_scale
    };

    for row in 0..dst_inter {
        let src_r = (start_row + row) % src_inter;
        let g_row = &gate_w[src_r * d_model..(src_r + 1) * d_model];
        let u_row = &up_w[src_r * d_model..(src_r + 1) * d_model];
        for c in 0..d_model {
            g_vals.push(<T as FloatElement>::from_f64(g_row[c] + next_jitter()));
            u_vals.push(<T as FloatElement>::from_f64(u_row[c] + next_jitter()));
        }
        for out_r in 0..d_model {
            let val = down_w[out_r * src_inter + src_r] + next_jitter();
            d_vals[out_r * dst_inter + row] = <T as FloatElement>::from_f64(val);
        }
    }

    let gate_proj = Linear {
        weight: Var::new(
            Tensor::from_slice_on([dst_inter, d_model], &g_vals, backend)
                .map_err(|e| e.to_string())?,
            true,
        )
        .map_err(|e| e.to_string())?,
        bias: None,
    };
    let up_proj = Linear {
        weight: Var::new(
            Tensor::from_slice_on([dst_inter, d_model], &u_vals, backend)
                .map_err(|e| e.to_string())?,
            true,
        )
        .map_err(|e| e.to_string())?,
        bias: None,
    };
    let down_proj = Linear {
        weight: Var::new(
            Tensor::from_slice_on([d_model, dst_inter], &d_vals, backend)
                .map_err(|e| e.to_string())?,
            true,
        )
        .map_err(|e| e.to_string())?,
        bias: None,
    };
    Ok(SwiGluExpert::from_parts(gate_proj, up_proj, down_proj))
}
