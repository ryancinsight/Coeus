//! Nelder–Mead step coefficients.

use coeus_core::{FloatElement, NumericElement};

use super::evaluate::{positive, within};
use super::report::ConfigError;
use crate::objective::ObjectiveScalar;

/// Nelder–Mead step coefficients.
#[derive(Clone, Copy, Debug)]
pub struct Coefficients<T> {
    /// Reflection `ρ > 0`.
    pub reflection: T,
    /// Expansion `χ > max(1, ρ)`.
    pub expansion: T,
    /// Contraction `γ ∈ (0, 1)`.
    pub contraction: T,
    /// Shrink `σ ∈ (0, 1)`.
    pub shrink: T,
}

impl<T: ObjectiveScalar> Coefficients<T> {
    /// The standard coefficients `(1, 2, ½, ½)` of Nelder & Mead and of ITK's
    /// `vnl_amoeba`.
    pub fn standard() -> Self {
        let half = <T as FloatElement>::from_f64(0.5);
        Self {
            reflection: T::ONE,
            expansion: <T as FloatElement>::from_f64(2.0),
            contraction: half,
            shrink: half,
        }
    }

    /// Gao & Han's dimension-adapted coefficients (2012, "Implementing the
    /// Nelder–Mead simplex algorithm with adaptive parameters", Comput. Optim.
    /// Appl. 51 259–277): `(1, 1 + 2/n, ¾ − 1/(2n), 1 − 1/n)`, which keep the
    /// expansion and shrink from degenerating as the dimension grows. They
    /// coincide with the standard coefficients at `n = 2`; below that the
    /// standard ones are returned.
    pub fn adaptive(dimension: usize) -> Self {
        if dimension < 2 {
            return Self::standard();
        }
        let n = dimension as f64;
        Self {
            reflection: T::ONE,
            expansion: <T as FloatElement>::from_f64(1.0 + 2.0 / n),
            contraction: <T as FloatElement>::from_f64(0.75 - 0.5 / n),
            shrink: <T as FloatElement>::from_f64(1.0 - 1.0 / n),
        }
    }

    /// Check `ρ > 0`, `χ > max(1, ρ)`, and `γ, σ ∈ (0, 1)`.
    ///
    /// # Errors
    ///
    /// [`ConfigError`] naming the first invalid coefficient.
    pub fn validate(&self) -> Result<(), ConfigError> {
        positive("reflection", self.reflection)?;
        let floor = NumericElement::to_f64(self.reflection).max(1.0);
        within("expansion", self.expansion, floor, f64::INFINITY)?;
        within("contraction", self.contraction, 0.0, 1.0)?;
        within("shrink", self.shrink, 0.0, 1.0)
    }
}
