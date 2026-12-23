//! Intermediate hidden-state distillation (layer alignment, optional
//! cross-dimension linear projectors, and masked cosine / RMS-normalized MSE loss).

use coeus_autograd::{no_grad_guard, Parameter, Var};
use coeus_core::{Float, FloatElement};
use coeus_nn::{Linear, Module, RMSNorm};
use coeus_tensor::Tensor;

/// Strategy for aligning student decoder block outputs with teacher decoder block outputs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LayerAlignment {
    /// Evenly spaced taps across both stacks, always including the final block.
    Uniform {
        /// Number of tap pairs to match (`>= 1`).
        num_taps: usize,
    },
    /// Explicit `(student_layer_idx, teacher_layer_idx)` pairs.
    Explicit(Vec<(usize, usize)>),
}

impl LayerAlignment {
    /// Resolve concrete `(student_layer_idx, teacher_layer_idx)` pairs for the given stack depths.
    ///
    /// # Errors
    ///
    /// Returns an error string if tap count is zero, stack depth is zero, or any
    /// explicit index is out of bounds.
    pub fn resolve(
        &self,
        student_layers: usize,
        teacher_layers: usize,
    ) -> Result<Vec<(usize, usize)>, String> {
        if student_layers == 0 || teacher_layers == 0 {
            return Err("student and teacher must each have at least 1 layer".to_owned());
        }
        match self {
            Self::Uniform { num_taps } => {
                if *num_taps == 0 {
                    return Err("LayerAlignment::Uniform requires num_taps >= 1".to_owned());
                }
                let mut pairs = Vec::with_capacity(*num_taps);
                for k in 0..*num_taps {
                    let s_pos = ((k + 1) * student_layers / num_taps).clamp(1, student_layers) - 1;
                    let t_pos = ((k + 1) * teacher_layers / num_taps).clamp(1, teacher_layers) - 1;
                    pairs.push((s_pos, t_pos));
                }
                Ok(pairs)
            }
            Self::Explicit(pairs) => {
                if pairs.is_empty() {
                    return Err("LayerAlignment::Explicit requires at least 1 pair".to_owned());
                }
                for &(s, t) in pairs {
                    if s >= student_layers {
                        return Err(format!(
                            "student tap layer {s} out of bounds for {student_layers} layers"
                        ));
                    }
                    if t >= teacher_layers {
                        return Err(format!(
                            "teacher tap layer {t} out of bounds for {teacher_layers} layers"
                        ));
                    }
                }
                Ok(pairs.clone())
            }
        }
    }
}

/// Loss objective applied between aligned student and teacher hidden states.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum HiddenDistillKind {
    /// Mean `1 - cosine_similarity(proj(h_s), h_t)` over active tokens.
    #[default]
    Cosine,
    /// Mean squared error between RMS-normalized `proj(h_s)` and RMS-normalized `h_t`.
    NormalizedMse,
}

/// Optional bias-free linear projectors mapping `student_dim -> teacher_dim`
/// for each aligned tap pair (identity when dimensions already match).
#[derive(Clone)]
pub struct HiddenDistillProjectors<T: Float + FloatElement, B: coeus_ops::BackendOps<T> + Default> {
    /// Per-pair projector (`None` when `student_dim == teacher_dim`).
    pub projectors: Vec<Option<Linear<T, B>>>,
}

impl<T: Float + FloatElement + coeus_cpu::RealScalar, B: coeus_ops::BackendOps<T> + Default>
    HiddenDistillProjectors<T, B>
{
    /// Construct projectors for `num_pairs` tap pairs.
    ///
    /// Uses identity (`None`) when `student_dim == teacher_dim`; otherwise
    /// allocates a bias-free trainable [`Linear`] projection per pair.
    ///
    /// # Errors
    ///
    /// Returns an error string if dimensions are zero or initialization fails.
    pub fn new(
        num_pairs: usize,
        student_dim: usize,
        teacher_dim: usize,
        seed: u64,
    ) -> Result<Self, String>
    where
        B: coeus_ops::RandomInitOps<T>,
    {
        if num_pairs == 0 {
            return Err("HiddenDistillProjectors requires num_pairs >= 1".to_owned());
        }
        if student_dim == 0 || teacher_dim == 0 {
            return Err("student_dim and teacher_dim must be >= 1".to_owned());
        }
        let mut projectors = Vec::with_capacity(num_pairs);
        for i in 0..num_pairs {
            if student_dim == teacher_dim {
                projectors.push(None);
            } else {
                let lin =
                    Linear::with_seed(student_dim, teacher_dim, false, seed.wrapping_add(i as u64))
                        .map_err(|e| e.to_string())?;
                projectors.push(Some(lin));
            }
        }
        Ok(Self { projectors })
    }

    /// Project student tap `pair_idx` into the teacher hidden dimension.
    ///
    /// # Errors
    ///
    /// Returns an error string if `pair_idx` is out of bounds or linear forward fails.
    pub fn project(&self, pair_idx: usize, h: &Var<T, B>) -> Result<Var<T, B>, String> {
        let proj = self
            .projectors
            .get(pair_idx)
            .ok_or_else(|| format!("projector index {pair_idx} out of bounds"))?;
        match proj {
            Some(lin) => lin.forward(h).map_err(|e| e.to_string()),
            None => Ok(h.clone()),
        }
    }

    /// Collect named trainable projector parameters (empty when dims match).
    #[must_use]
    pub fn named_parameters(&self) -> Vec<Parameter<T, B>> {
        let mut out = Vec::new();
        for (i, opt) in self.projectors.iter().enumerate() {
            if let Some(lin) = opt {
                for p in lin.named_parameters() {
                    out.push(p.with_prefix(&format!("hidden_distill.proj.{i}")));
                }
            }
        }
        out
    }

    /// Write updated trainable projector parameters back in order.
    pub fn load_parameters(&mut self, params: &[Var<T, B>]) {
        let mut cursor = 0usize;
        for lin in self.projectors.iter_mut().flatten() {
            let n = lin.parameters().len();
            lin.load_parameters(&params[cursor..cursor + n]);
            cursor += n;
        }
    }
}

/// Compute masked hidden-state distillation loss averaged across aligned tap pairs
/// using device-resident autograd operations.
///
/// # Errors
///
/// Returns an error string on slice/shape mismatch, invalid `eps`, or backend failure.
pub fn compute_hidden_distill_loss<T, B>(
    student_taps: &[Var<T, B>],
    teacher_taps: &[Tensor<T, B>],
    assistant_mask: &[bool],
    projectors: &HiddenDistillProjectors<T, B>,
    kind: HiddenDistillKind,
    eps: f64,
) -> Result<Var<T, B>, String>
where
    T: Float + FloatElement + coeus_cpu::RealScalar,
    B: coeus_ops::BackendOps<T> + Default,
{
    let num_pairs = student_taps.len();
    if num_pairs == 0 {
        return Err("compute_hidden_distill_loss requires at least 1 tap pair".to_owned());
    }
    if teacher_taps.len() != num_pairs || projectors.projectors.len() != num_pairs {
        return Err(format!(
            "tap/projector count mismatch: student={num_pairs}, teacher={}, projectors={}",
            teacher_taps.len(),
            projectors.projectors.len()
        ));
    }
    if !eps.is_finite() || eps <= 0.0 {
        return Err(format!("eps must be finite and > 0, got {eps}"));
    }

    let backend = B::default();
    let total_tokens = assistant_mask.len();
    let active_count = assistant_mask.iter().filter(|&&m| m).count();
    if active_count == 0 {
        return Var::new(
            Tensor::zeros_on([1], &backend).map_err(|e| e.to_string())?,
            false,
        )
        .map_err(|e| e.to_string());
    }

    let mask_vals: Vec<T> = assistant_mask
        .iter()
        .map(|&m| if m { T::ONE } else { T::ZERO })
        .collect();
    let mask_1d = Var::new(
        Tensor::from_slice_on([total_tokens], &mask_vals, &backend).map_err(|e| e.to_string())?,
        false,
    )
    .map_err(|e| e.to_string())?;
    let mask_2d =
        coeus_autograd::reshape(&mask_1d, [total_tokens, 1]).map_err(|e| e.to_string())?;
    let inv_active = Var::new(
        Tensor::full_on(
            [1],
            <T as FloatElement>::from_f64(1.0 / <f64 as FloatElement>::from_count(active_count)),
            &backend,
        )
        .map_err(|e| e.to_string())?,
        false,
    )
    .map_err(|e| e.to_string())?;
    let one_var = Var::new(
        Tensor::full_on([1], T::ONE, &backend).map_err(|e| e.to_string())?,
        false,
    )
    .map_err(|e| e.to_string())?;
    let eps_t = <T as FloatElement>::from_f64(eps);

    let mut total_loss: Option<Var<T, B>> = None;
    for i in 0..num_pairs {
        let s_shape = student_taps[i].tensor.shape();
        let t_shape = teacher_taps[i].shape();
        if s_shape.len() < 2 || t_shape.len() < 2 {
            return Err("hidden taps must have rank >= 2".to_owned());
        }
        let d_s = s_shape[s_shape.len() - 1];
        let d_t = t_shape[t_shape.len() - 1];
        let n_s: usize = s_shape[..s_shape.len() - 1].iter().product();
        let n_t: usize = t_shape[..t_shape.len() - 1].iter().product();
        if n_s != total_tokens || n_t != total_tokens {
            return Err(format!(
                "tap[{i}] token count mismatch: student={n_s}, teacher={n_t}, mask={total_tokens}"
            ));
        }

        let s_2d = coeus_autograd::reshape(&student_taps[i], [total_tokens, d_s])
            .map_err(|e| e.to_string())?;
        let s_proj = projectors.project(i, &s_2d)?;
        if s_proj.tensor.shape() != [total_tokens, d_t] {
            return Err(format!(
                "projected student tap[{i}] shape {:?} does not match teacher [{total_tokens}, {d_t}]",
                s_proj.tensor.shape()
            ));
        }
        let t_2d = Var::new(teacher_taps[i].reshape([total_tokens, d_t]), false)
            .map_err(|e| e.to_string())?;

        let pair_loss = match kind {
            HiddenDistillKind::Cosine => {
                let sim = coeus_autograd::cosine_similarity(&s_proj, &t_2d, 1, eps_t)
                    .map_err(|e| e.to_string())?;
                let dist = coeus_autograd::sub(&one_var, &sim).map_err(|e| e.to_string())?;
                let masked = coeus_autograd::mul(&dist, &mask_1d).map_err(|e| e.to_string())?;
                let sum = coeus_autograd::sum(&masked).map_err(|e| e.to_string())?;
                coeus_autograd::mul(&sum, &inv_active).map_err(|e| e.to_string())?
            }
            HiddenDistillKind::NormalizedMse => {
                let unit_weight = Var::new(
                    Tensor::ones_on([d_t], &backend).map_err(|e| e.to_string())?,
                    false,
                )
                .map_err(|e| e.to_string())?;
                let unit_norm =
                    RMSNorm::<T, B>::from_parts(unit_weight, eps).map_err(|e| e.to_string())?;
                let s_norm = unit_norm.forward(&s_proj).map_err(|e| e.to_string())?;
                let t_norm = {
                    let _g = no_grad_guard();
                    unit_norm.forward(&t_2d).map_err(|e| e.to_string())?
                };
                let diff = coeus_autograd::sub(&s_norm, &t_norm).map_err(|e| e.to_string())?;
                let sq = coeus_autograd::mul(&diff, &diff).map_err(|e| e.to_string())?;
                let per_tok = coeus_autograd::mean_axis(&sq, 1).map_err(|e| e.to_string())?;
                let masked = coeus_autograd::mul(&per_tok, &mask_2d).map_err(|e| e.to_string())?;
                let sum = coeus_autograd::sum(&masked).map_err(|e| e.to_string())?;
                coeus_autograd::mul(&sum, &inv_active).map_err(|e| e.to_string())?
            }
        };

        total_loss = Some(match total_loss {
            Some(acc) => coeus_autograd::add(&acc, &pair_loss).map_err(|e| e.to_string())?,
            None => pair_loss,
        });
    }

    let summed = total_loss.ok_or("no hidden distill pairs accumulated")?;
    if num_pairs == 1 {
        return Ok(summed);
    }
    let inv_pairs = Var::new(
        Tensor::full_on(
            [1],
            <T as FloatElement>::from_f64(1.0 / <f64 as FloatElement>::from_count(num_pairs)),
            &backend,
        )
        .map_err(|e| e.to_string())?,
        false,
    )
    .map_err(|e| e.to_string())?;
    coeus_autograd::mul(&summed, &inv_pairs).map_err(|e| e.to_string())
}
