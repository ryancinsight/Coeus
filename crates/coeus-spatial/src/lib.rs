//! Cartesian morphology, distance and level-set kernels for contiguous host tensor storage.
//!
//! The 3-D kernels use `[z, y, x]` with x contiguous. Morphology accepts any positive rank. Geometry,
//! distances and level-set samples use one common unit. A singleton z axis
//! represents a 2-D plane. No device transfers are performed here.
#![forbid(unsafe_code)]
#![deny(missing_docs)]

use aequitas::{systems::si::dimensions, unit::Unit};
use gaia_cartesian::CartesianSampling;

mod distance;
mod front;
pub mod morphology;
pub use distance::{distance_map, Measure};
pub use front::{
    arrival, flat_row, maintain_distance, redistance_sample, seed_distance, upwind, upwind_band,
};

/// Validated Cartesian lattice with axes in tensor storage order.
#[derive(Clone, Copy, Debug)]
pub struct Grid3 {
    dims: [usize; 3],
    spacing: [f64; 3],
    count: usize,
}

impl Grid3 {
    /// Accept dimensions and spacings in the same order, in one chosen length unit.
    pub fn new(dims: [usize; 3], spacing: [f64; 3]) -> Result<Self, &'static str> {
        if dims.contains(&0) || spacing.iter().any(|&h| !h.is_finite() || h <= 0.0) {
            return Err("expected positive extents and finite positive spacing");
        }
        let count = dims
            .into_iter()
            .try_fold(1usize, usize::checked_mul)
            .filter(|&n| n <= isize::MAX as usize / size_of::<f64>())
            .ok_or("grid exceeds addressable physical storage")?;
        Ok(Self {
            dims,
            spacing,
            count,
        })
    }

    /// Import Gaia sampling in the caller's coordinate unit and axis order.
    pub fn from_sampling<U: Unit<dimensions::Length>>(
        sampling: CartesianSampling<f64, U, 3>,
    ) -> Result<Self, &'static str> {
        Self::new(sampling.shape(), sampling.spacing_in_unit())
    }

    /// Extents, with the contiguous dimension last.
    pub const fn dims(self) -> [usize; 3] {
        self.dims
    }

    /// Sample count.
    pub const fn count(self) -> usize {
        self.count
    }

    /// Per-axis displacement of one index in the given coordinate unit.
    pub const fn spacing(self) -> [f64; 3] {
        self.spacing
    }

    fn check(self, len: usize) -> Result<(), &'static str> {
        if len != self.count {
            return Err("buffer length differs from grid size");
        }
        Ok(())
    }
}
