//! Named three-axis grid spacing.
//!
//! A finite-difference stencil scales each axis by its own spacing. A
//! positional `[T; 3]` accepts both a unit slip (millimetres stored as if
//! they were metres) and an axis slip (image order `(dz, dy, dx)` written
//! into `(dx, dy, dz)`). [`GridSpacing3`] names the axes and stores each one
//! as an aequitas length in canonical SI metres.

use aequitas::systems::si::dimensions::Length as LengthDimension;
use aequitas::systems::si::quantities::Length;
use aequitas::unit::Unit;
use eunomia::UnitScalar;
use leto_ops::Axis;

// TODO(leto#548): adopt leto's shared spacing type when leto-ops constructors
// take named lengths. This record is the coeus boundary until then; do not
// add a second grid type beside it.

/// Per-axis spacing of a row-major `[nx, ny, nz]` grid.
///
/// `x` is the outermost axis ([`Axis::X`], index 0), `y` the middle axis, and
/// `z` the contiguous axis. Constructing the value names each axis, so an
/// image-order triple has to be assigned field by field.
///
/// Lengths are aequitas quantities stored in metres. [`Self::into_base`] is the
/// raw `(dx, dy, dz)` the kernels apply, converted once at preparation.
///
/// `StaggeredLeapfrog3D::cfl_limit` returns the dimensionless Courant factor
/// `Δt · c / Δx`. For a wave speed of one metre per second the stable step, in
/// seconds, is that factor times the `x` spacing in metres. Leto still returns
/// the raw factor ([leto#548](https://github.com/ryancinsight/leto/issues/548));
/// multiply it by the spacing with aequitas at the call site. This type does
/// not recompute the factor.
///
/// An array is not a spacing:
///
/// ```compile_fail,E0308
/// use coeus_ops::GridSpacing3;
/// fn prepare(spacing: GridSpacing3<f64>) {}
/// prepare([2.0e-4_f64, 1.0e-4, 1.0e-4]);
/// ```
///
/// A duration is a different dimension:
///
/// ```compile_fail,E0308
/// use aequitas::systems::si::quantities::Time;
/// use coeus_ops::GridSpacing3;
/// let step = Time::from_base(1.0e-6_f64);
/// let _ = GridSpacing3::new(step, step, step);
/// ```
///
/// # Examples
///
/// ```
/// use aequitas::systems::si::quantities::Length;
/// use aequitas::systems::si::units::Millimeter;
/// use coeus_ops::GridSpacing3;
///
/// let spacing = GridSpacing3::from_unit::<Millimeter>(0.1, 0.2, 0.4);
/// assert_eq!(spacing.x, Length::from_unit::<Millimeter>(0.1));
/// assert_eq!(spacing.into_base()[0], spacing.x.into_base());
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GridSpacing3<T> {
    /// Spacing along the outermost row-major axis ([`Axis::X`], index 0).
    pub x: Length<T>,
    /// Spacing along the middle axis ([`Axis::Y`], index 1).
    pub y: Length<T>,
    /// Spacing along the contiguous axis ([`Axis::Z`], index 2).
    pub z: Length<T>,
}

impl<T> GridSpacing3<T> {
    /// Spacing from three lengths that are already dimensioned.
    #[inline]
    #[must_use]
    pub const fn new(x: Length<T>, y: Length<T>, z: Length<T>) -> Self {
        Self { x, y, z }
    }

    /// Spacing from values already expressed in metres.
    ///
    /// `from_base` on an aequitas length stores its argument as metres. A
    /// caller holding millimetres uses [`Self::from_unit`] instead of scaling
    /// the number by hand.
    #[inline]
    #[must_use]
    pub const fn from_base_metres(x: T, y: T, z: T) -> Self {
        Self::new(
            Length::from_base(x),
            Length::from_base(y),
            Length::from_base(z),
        )
    }

    /// Spacing from three values expressed in one linear length unit.
    ///
    /// The unit's scale is aequitas's. `from_unit::<Millimeter>(0.1, 0.1, 0.1)`
    /// and `from_base_metres` of those converted metres describe the same grid.
    #[inline]
    #[must_use]
    pub fn from_unit<U>(x: T, y: T, z: T) -> Self
    where
        T: UnitScalar,
        U: Unit<LengthDimension>,
    {
        Self::new(
            Length::from_unit::<U>(x),
            Length::from_unit::<U>(y),
            Length::from_unit::<U>(z),
        )
    }

    /// The length bound to `axis`.
    #[inline]
    #[must_use]
    pub fn along(self, axis: Axis) -> Length<T> {
        match axis {
            Axis::X => self.x,
            Axis::Y => self.y,
            Axis::Z => self.z,
        }
    }

    /// Metres `[x, y, z]`, in [`Axis`] index order.
    ///
    /// This is the once-per-call conversion at the kernel boundary. Sweeps
    /// consume the returned scalars and do not re-enter the quantity type.
    #[inline]
    #[must_use]
    pub fn into_base(self) -> [T; 3] {
        [self.x.into_base(), self.y.into_base(), self.z.into_base()]
    }
}

#[cfg(test)]
mod tests {
    #![expect(
        clippy::unwrap_used,
        reason = "test assertions surface failures immediately by design"
    )]

    use aequitas::systems::si::quantities::{Length, Time, Velocity};
    use aequitas::systems::si::units::Millimeter;
    use leto_ops::{Axis, StaggeredLeapfrog3D};

    use super::GridSpacing3;

    #[test]
    fn spacing_stores_three_scalars() {
        assert_eq!(
            std::mem::size_of::<GridSpacing3<f64>>(),
            3 * std::mem::size_of::<f64>()
        );
        assert_eq!(
            std::mem::size_of::<GridSpacing3<f32>>(),
            3 * std::mem::size_of::<f32>()
        );
        assert_eq!(
            std::mem::align_of::<GridSpacing3<f64>>(),
            std::mem::align_of::<f64>()
        );
    }

    #[test]
    fn base_components_follow_axis_index() {
        let spacing = GridSpacing3::from_base_metres(2.0e-4_f64, 1.0e-4, 0.5e-4);
        let base = spacing.into_base();
        assert_eq!(base[Axis::X.index()], spacing.along(Axis::X).into_base());
        assert_eq!(base[Axis::Y.index()], spacing.along(Axis::Y).into_base());
        assert_eq!(base[Axis::Z.index()], spacing.along(Axis::Z).into_base());
        assert_eq!(base, [2.0e-4, 1.0e-4, 0.5e-4]);
    }

    #[test]
    fn millimetre_values_round_trip_in_that_unit() {
        let spacing = GridSpacing3::<f64>::from_unit::<Millimeter>(0.1, 0.25, 1.5);
        assert_eq!(spacing.x.in_unit::<Millimeter>(), 0.1);
        assert_eq!(spacing.y.in_unit::<Millimeter>(), 0.25);
        assert_eq!(spacing.z.in_unit::<Millimeter>(), 1.5);
        assert_eq!(spacing.x, Length::from_unit::<Millimeter>(0.1));
        assert_eq!(spacing.into_base()[0], spacing.x.into_base());
    }

    #[test]
    fn f32_millimetre_spacing_matches_the_length_conversion() {
        let spacing = GridSpacing3::<f32>::from_unit::<Millimeter>(0.1, 0.1, 0.1);
        let length = Length::<f32>::from_unit::<Millimeter>(0.1);
        assert_eq!(spacing.into_base(), [length.into_base(); 3]);
    }

    /// Leto's factor is `Δt · c / Δx`. At one metre per second the product
    /// with the x spacing is a time, and its seconds equal the raw product.
    #[test]
    fn unit_wave_speed_step_is_the_courant_factor_times_x_spacing() {
        let spacing = GridSpacing3::from_base_metres(1.5e-3_f64, 2.5e-3, 0.5e-3);
        let [dx, dy, dz] = spacing.into_base();
        let operator = StaggeredLeapfrog3D::new(4, dx, dy, dz).unwrap();
        let factor = operator.cfl_limit(3);
        let speed = Velocity::from_base(1.0);
        let step: Time<f64> = spacing.x / speed * factor;
        assert_eq!(step.into_base(), factor * spacing.x.into_base());
    }
}
