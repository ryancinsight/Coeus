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

/// Why a kernel refused its input.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum KernelError {
    /// An extent is zero, the rank is zero, or a spacing is not positive and finite.
    #[error("expected positive extents and finite positive spacing")]
    Grid,
    /// The shape or the footprint exceeds addressable storage.
    #[error("shape or footprint exceeds addressable storage")]
    TooLarge,
    /// A buffer does not match the grid, or the active band and its buffers differ.
    #[error("buffer length differs from the grid or the active band")]
    Length,
    /// A sample, a speed or the value beyond the image is not finite.
    #[error("expected finite samples, speeds and boundary")]
    NotFinite,
    /// The footprint is empty, or its size, anchor or radius is not valid.
    #[error("invalid footprint, anchor or radius")]
    Footprint,
}

/// Validated Cartesian lattice with axes in tensor storage order.
#[derive(Clone, Copy, Debug)]
pub struct Grid3 {
    dims: [usize; 3],
    spacing: [f64; 3],
    count: usize,
}

impl Grid3 {
    /// Accept dimensions and spacings in the same order, in one chosen length unit.
    pub fn new(dims: [usize; 3], spacing: [f64; 3]) -> Result<Self, KernelError> {
        if dims.contains(&0) || spacing.iter().any(|&h| !h.is_finite() || h <= 0.0) {
            return Err(KernelError::Grid);
        }
        let count = dims
            .into_iter()
            .try_fold(1usize, usize::checked_mul)
            .filter(|&n| n <= isize::MAX as usize / size_of::<f64>())
            .ok_or(KernelError::TooLarge)?;
        Ok(Self {
            dims,
            spacing,
            count,
        })
    }

    /// Import Gaia sampling in the caller's coordinate unit and axis order.
    pub fn from_sampling<U: Unit<dimensions::Length>>(
        sampling: CartesianSampling<f64, U, 3>,
    ) -> Result<Self, KernelError> {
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

    fn check(self, len: usize) -> Result<(), KernelError> {
        if len != self.count {
            return Err(KernelError::Length);
        }
        Ok(())
    }
}

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeExample;
