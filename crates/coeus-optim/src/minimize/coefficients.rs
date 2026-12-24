//! Nelder–Mead step coefficients and acceptance rules.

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

/// Which Nelder–Mead step decides between reflection, expansion,
/// contraction and shrink. Both use the same [`Coefficients`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SimplexRule {
    /// Lagarias, Reeds, Wright & Wright 1998 (SIAM J. Optim. 9(1) 112–147),
    /// the iteration of MATLAB's `fminsearch` and SciPy's Nelder–Mead:
    /// expand when the expansion beats the reflection, contract outside
    /// (accepted if no worse than the reflection) or inside (accepted if
    /// better than the worst vertex), shrink otherwise. The default, as the
    /// analysed, published form that shrinks only when no contraction
    /// improves the worst vertex, and the more accurate per evaluation: with
    /// ITK's defaults otherwise (500 evaluations, tolerances `10⁻⁸`/`10⁻¹⁰`)
    /// it meets the tolerances on Rosenbrock from `(−1.2, 1)` in 219
    /// evaluations to vnl's 321, and on `Σ j(xⱼ − cⱼ)²` in four dimensions
    /// ends at `1.5·10⁻⁴` where vnl ends at 4.6.
    #[default]
    Lagarias,
    /// ITK's `vnl_amoeba` (`vnl_amoeba.cxx` `vnl_amoebaFit::amoeba`), for
    /// step-for-step parity with ITK `AmoebaOptimizerv4` and SimpleITK's
    /// `Amoeba`: the reflection is kept when it beats the second-worst
    /// vertex, replaced by the expansion only when that beats the best
    /// vertex; otherwise one contraction toward the better of the reflection
    /// and the worst vertex is kept only when it beats the best vertex, and
    /// the simplex shrinks otherwise. That last test shrinks far more often
    /// than Lagarias's. Ties sort by value only (vnl's `qsort` is unstable,
    /// so its tie order is not reproducible).
    Vnl,
}
