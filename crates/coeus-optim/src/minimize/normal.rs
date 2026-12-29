//! Seeded standard-normal variates for the stochastic members of the family.
//!
//! Backed by [`tyche_core::StandardNormal`] (counter-addressed Box–Muller over
//! `SplitMix64`) and a domain-separated [`tyche_core::Counter`] stream for
//! Rademacher signs.

use tyche_core::{Counter, Seed, SplitMix64, StandardNormal, UserDomain};

const SIGN_DOMAIN_TAG: u64 = u64::from_le_bytes(*b"coptsgn1");
type SignStream = Counter<UserDomain<SIGN_DOMAIN_TAG>, SplitMix64>;

/// A deterministic standard-normal stream: one seed, one sequence.
pub(crate) struct NormalVariates {
    seed: Seed,
    normal_draw: u64,
    sign_draw: u64,
    spare: Option<f64>,
}

impl NormalVariates {
    pub(crate) const fn new(seed: u64) -> Self {
        Self {
            seed: Seed::new(seed),
            normal_draw: 0,
            sign_draw: 0,
            spare: None,
        }
    }

    /// The next `N(0, 1)` deviate.
    pub(crate) fn next(&mut self) -> f64 {
        if let Some(spare) = self.spare.take() {
            return spare;
        }
        let draw = self.normal_draw;
        self.normal_draw = self.normal_draw.wrapping_add(1);
        let [z0, z1] = StandardNormal::<f64, SplitMix64>::pair_at(self.seed, draw, 0);
        self.spare = Some(z1);
        z0
    }

    /// The next uniform sign, `+1` or `-1`, each with probability one half.
    pub(crate) fn sign(&mut self) -> f64 {
        let draw = self.sign_draw;
        self.sign_draw = self.sign_draw.wrapping_add(1);
        if SignStream::word(self.seed, draw, 0) & 1 == 0 {
            -1.0
        } else {
            1.0
        }
    }
}
