//! Seeded standard-normal variates for the stochastic members of the family.
//!
//! The uniform stream is Leto's `Xorshift64` (Marsaglia 2003, "Xorshift
//! RNGs", J. Stat. Softw. 8(14), with Vigna's `*` output multiplier), already
//! a dependency of this crate, so no second generator enters the graph. The
//! normal transform is the Marsaglia–Bray polar method (Marsaglia & Bray 1964,
//! "A convenient method for generating normal variables", SIAM Review 6(3)
//! 260–264), which needs no trigonometry and yields deviates in pairs.

use leto_ops::Xorshift64;

/// A deterministic standard-normal stream: one seed, one sequence.
pub(crate) struct NormalVariates {
    uniform: Xorshift64,
    spare: Option<f64>,
}

impl NormalVariates {
    pub(crate) const fn new(seed: u64) -> Self {
        Self {
            uniform: Xorshift64::new(seed),
            spare: None,
        }
    }

    /// The next `N(0, 1)` deviate.
    pub(crate) fn next(&mut self) -> f64 {
        if let Some(spare) = self.spare.take() {
            return spare;
        }
        loop {
            let u = 2.0 * self.uniform.next_unit_f64() - 1.0;
            let v = 2.0 * self.uniform.next_unit_f64() - 1.0;
            let radius = u * u + v * v;
            if radius > 0.0 && radius < 1.0 {
                let factor = (-2.0 * radius.ln() / radius).sqrt();
                self.spare = Some(v * factor);
                return u * factor;
            }
        }
    }

    /// The next uniform sign, `+1` or `-1`, each with probability one half.
    pub(crate) fn sign(&mut self) -> f64 {
        if self.uniform.next_unit_f64() < 0.5 {
            -1.0
        } else {
            1.0
        }
    }
}
