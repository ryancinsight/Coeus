use core::ops::{Add, Sub};

use aequitas::{
    dimension::{CbrtDimension, DivideDimension, MultiplyDimension, SqrtDimension},
    systems::si::dimensions::Dimensionless,
    Quantity,
};
use coeus_core::Float;
use coeus_ops::BackendOps;

use super::{graph::require_recording, Error, Variable};

/// Add compatible physical quantities according to Aequitas's additive laws.
///
/// # Errors
///
/// Returns an error for disabled recording or backend failure.
pub fn add<'scope, T, B, L, R, O>(
    lhs: &Variable<'scope, T, B, L>,
    rhs: &Variable<'scope, T, B, R>,
) -> Result<Variable<'scope, T, B, O>, Error<B::Error>>
where
    T: Float,
    B: BackendOps<T> + Default,
    Quantity<T, L>: Add<Quantity<T, R>, Output = Quantity<T, O>>,
{
    require_recording()?;
    crate::add(&lhs.inner, &rhs.inner)
        .map(Variable::new)
        .map_err(Error::Backend)
}

/// Subtract compatible physical quantities according to Aequitas's laws.
///
/// # Errors
///
/// Returns an error for disabled recording or backend failure.
pub fn sub<'scope, T, B, L, R, O>(
    lhs: &Variable<'scope, T, B, L>,
    rhs: &Variable<'scope, T, B, R>,
) -> Result<Variable<'scope, T, B, O>, Error<B::Error>>
where
    T: Float,
    B: BackendOps<T> + Default,
    Quantity<T, L>: Sub<Quantity<T, R>, Output = Quantity<T, O>>,
{
    require_recording()?;
    crate::sub(&lhs.inner, &rhs.inner)
        .map(Variable::new)
        .map_err(Error::Backend)
}

/// Multiply canonical physical quantities, adding their SI exponents.
///
/// # Errors
///
/// Returns an error for disabled recording or backend failure.
pub fn mul<'scope, T, B, L, R, O>(
    lhs: &Variable<'scope, T, B, L>,
    rhs: &Variable<'scope, T, B, R>,
) -> Result<Variable<'scope, T, B, O>, Error<B::Error>>
where
    T: Float,
    B: BackendOps<T> + Default,
    L: MultiplyDimension<R, Output = O>,
{
    require_recording()?;
    crate::mul(&lhs.inner, &rhs.inner)
        .map(Variable::new)
        .map_err(Error::Backend)
}

/// Divide canonical physical quantities, subtracting their SI exponents.
///
/// # Errors
///
/// Returns an error for disabled recording or backend failure. Operand
/// magnitudes follow the numerical backend's division semantics.
pub fn div<'scope, T, B, L, R, O>(
    lhs: &Variable<'scope, T, B, L>,
    rhs: &Variable<'scope, T, B, R>,
) -> Result<Variable<'scope, T, B, O>, Error<B::Error>>
where
    T: Float,
    B: BackendOps<T> + Default,
    L: DivideDimension<R, Output = O>,
{
    require_recording()?;
    crate::div(&lhs.inner, &rhs.inner)
        .map(Variable::new)
        .map_err(Error::Backend)
}

/// Natural logarithm of a positive dimensionless ratio.
///
/// # Errors
///
/// Returns an error for disabled recording or backend failure. Operand
/// magnitudes follow the numerical backend's logarithm semantics.
pub fn log<'scope, T, B>(
    value: &Variable<'scope, T, B, Dimensionless>,
) -> Result<Variable<'scope, T, B, Dimensionless>, Error<B::Error>>
where
    T: Float,
    B: BackendOps<T> + Default,
{
    require_recording()?;
    crate::log(&value.inner)
        .map(Variable::new)
        .map_err(Error::Backend)
}

/// Negation of a physical quantity, preserving its dimension.
///
/// # Errors
///
/// Returns an error for disabled recording or backend failure.
pub fn neg<'scope, T, B, D>(
    value: &Variable<'scope, T, B, D>,
) -> Result<Variable<'scope, T, B, D>, Error<B::Error>>
where
    T: Float,
    B: BackendOps<T> + Default,
{
    require_recording()?;
    crate::neg(&value.inner)
        .map(Variable::new)
        .map_err(Error::Backend)
}

/// Exponential of a dimensionless ratio, the inverse of [`log`].
///
/// # Errors
///
/// Returns an error for disabled recording or backend failure. Operand
/// magnitudes follow the numerical backend's exponential semantics.
pub fn exp<'scope, T, B>(
    value: &Variable<'scope, T, B, Dimensionless>,
) -> Result<Variable<'scope, T, B, Dimensionless>, Error<B::Error>>
where
    T: Float,
    B: BackendOps<T> + Default,
{
    require_recording()?;
    crate::exp(&value.inner)
        .map(Variable::new)
        .map_err(Error::Backend)
}

/// Square root of a physical quantity, halving its SI exponents.
///
/// The output dimension is the type-level square root of the input
/// dimension, so an area yields a length and a squared length yields the
/// length itself; dimensions with an odd exponent do not implement the
/// root and fail at the type boundary.
///
/// # Errors
///
/// Returns an error for disabled recording or backend failure. Operand
/// magnitudes follow the numerical backend's square-root semantics.
pub fn sqrt<'scope, T, B, D, O>(
    value: &Variable<'scope, T, B, D>,
) -> Result<Variable<'scope, T, B, O>, Error<B::Error>>
where
    T: Float + coeus_core::FloatElement,
    B: BackendOps<T> + Default,
    D: SqrtDimension<Output = O>,
{
    require_recording()?;
    crate::sqrt(&value.inner)
        .map(Variable::new)
        .map_err(Error::Backend)
}

/// Square of a physical quantity, doubling its SI exponents.
///
/// The output dimension is the type-level product of the input dimension
/// with itself, so `Length` squared is an `Area`. Markers normalize to the
/// base marker, matching `mul`.
///
/// # Errors
///
/// Returns an error for disabled recording or backend failure. Operand
/// magnitudes follow the numerical backend's multiplication semantics.
pub fn square<'scope, T, B, D, O>(
    value: &Variable<'scope, T, B, D>,
) -> Result<Variable<'scope, T, B, O>, Error<B::Error>>
where
    T: Float,
    B: BackendOps<T> + Default,
    D: MultiplyDimension<D, Output = O>,
{
    require_recording()?;
    crate::mul(&value.inner, &value.inner)
        .map(Variable::new)
        .map_err(Error::Backend)
}

/// Cube of a physical quantity, tripling its SI exponents.
///
/// The output dimension is the type-level square times the input, so
/// `Length` cubed is a `Volume`. Markers normalize to the base marker,
/// matching `mul`.
///
/// # Errors
///
/// Returns an error for disabled recording or backend failure. Operand
/// magnitudes follow the numerical backend's multiplication semantics.
pub fn cube<'scope, T, B, D, S, O>(
    value: &Variable<'scope, T, B, D>,
) -> Result<Variable<'scope, T, B, O>, Error<B::Error>>
where
    T: Float,
    B: BackendOps<T> + Default,
    D: MultiplyDimension<D, Output = S>,
    S: MultiplyDimension<D, Output = O>,
{
    require_recording()?;
    let squared = crate::mul(&value.inner, &value.inner).map_err(Error::Backend)?;
    crate::mul(&squared, &value.inner)
        .map(Variable::new)
        .map_err(Error::Backend)
}

/// Reciprocal of a physical quantity, negating its SI exponents.
///
/// The output dimension is the type-level quotient of the dimensionless
/// dimension by the input, so `Time` inverts to `ReciprocalTime`. Markers
/// normalize to the base marker, matching `div`. Magnitudes follow the
/// backend's `x⁻¹` power semantics (IEEE division: `1/0 = +inf`).
///
/// # Errors
///
/// Returns an error for disabled recording or backend failure.
pub fn recip<'scope, T, B, D, O>(
    value: &Variable<'scope, T, B, D>,
) -> Result<Variable<'scope, T, B, O>, Error<B::Error>>
where
    T: Float + coeus_core::FloatElement + core::ops::Neg<Output = T>,
    B: BackendOps<T> + Default,
    B::DeviceBuffer<T>:
        coeus_core::CpuAddressableStorage<T> + coeus_core::CpuAddressableStorageMut<T>,
    Dimensionless: DivideDimension<D, Output = O>,
{
    require_recording()?;
    crate::pow(&value.inner, -1.0)
        .map(Variable::new)
        .map_err(Error::Backend)
}

/// Cube root of a physical quantity, thirding its SI exponents.
///
/// The output dimension is the type-level cube root of the input
/// dimension, so a volume yields a length; dimensions with an exponent
/// that is not a multiple of three do not implement the root and fail at
/// the type boundary. Magnitudes follow the backend's `x^(1/3)` power
/// semantics over the tracked inner op.
///
/// # Errors
///
/// Returns an error for disabled recording or backend failure.
pub fn cbrt<'scope, T, B, D, O>(
    value: &Variable<'scope, T, B, D>,
) -> Result<Variable<'scope, T, B, O>, Error<B::Error>>
where
    T: Float + coeus_core::FloatElement + core::ops::Neg<Output = T>,
    B: BackendOps<T> + Default,
    B::DeviceBuffer<T>:
        coeus_core::CpuAddressableStorage<T> + coeus_core::CpuAddressableStorageMut<T>,
    D: CbrtDimension<Output = O>,
{
    require_recording()?;
    crate::pow(&value.inner, 1.0 / 3.0)
        .map(Variable::new)
        .map_err(Error::Backend)
}

/// Sine of a dimensionless ratio (angle in radians).
///
/// # Errors
///
/// Returns an error for disabled recording or backend failure. Operand
/// magnitudes follow the numerical backend's sine semantics.
pub fn sin<'scope, T, B>(
    value: &Variable<'scope, T, B, Dimensionless>,
) -> Result<Variable<'scope, T, B, Dimensionless>, Error<B::Error>>
where
    T: Float,
    B: BackendOps<T> + Default,
{
    require_recording()?;
    crate::sin(&value.inner)
        .map(Variable::new)
        .map_err(Error::Backend)
}

/// Cosine of a dimensionless ratio (angle in radians).
///
/// # Errors
///
/// Returns an error for disabled recording or backend failure. Operand
/// magnitudes follow the numerical backend's cosine semantics.
pub fn cos<'scope, T, B>(
    value: &Variable<'scope, T, B, Dimensionless>,
) -> Result<Variable<'scope, T, B, Dimensionless>, Error<B::Error>>
where
    T: Float,
    B: BackendOps<T> + Default,
{
    require_recording()?;
    crate::cos(&value.inner)
        .map(Variable::new)
        .map_err(Error::Backend)
}

/// Sum a field whose physical quantity supports addition with itself.
///
/// # Errors
///
/// Returns an error for disabled recording or backend failure.
pub fn sum<'scope, T, B, D>(
    value: &Variable<'scope, T, B, D>,
) -> Result<Variable<'scope, T, B, D>, Error<B::Error>>
where
    T: Float + leto_ops::Scalar,
    B: BackendOps<T> + Default,
    Quantity<T, D>: Add<Output = Quantity<T, D>>,
{
    require_recording()?;
    crate::sum(&value.inner)
        .map(Variable::new)
        .map_err(Error::Backend)
}
