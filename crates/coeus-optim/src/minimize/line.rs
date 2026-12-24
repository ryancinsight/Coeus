//! One-dimensional minimization along a ray, shared by Powell and
//! gradient descent with line search.
//!
//! Both optimizers reduce a step to the minimum of `φ(x) = f(origin + x·d)`
//! over the scalar `x` inside three abscissae whose middle value is no greater
//! than the outer two: Powell brackets by golden-ratio expansion and refines
//! by Brent's parabolic/golden method, gradient descent refines its
//! learning-rate interval by golden section alone. The ray itself is a
//! closure, so this module never sees parameters or scales.

use coeus_core::FloatElement;

use super::report::MinimizerError;
use crate::objective::ObjectiveScalar;

/// Golden-ratio expansions before [`bracket_minimum`] stops growing: past
/// `φ⁶⁴ ≈ 2·10¹³` initial steps the ray is descending without bound at any
/// scale a registration parameter can take, so the last point is returned.
const MAX_BRACKET_EXPANSIONS: usize = 64;

/// Three abscissae `outer`, `middle`, `far` with `f(middle)` no greater than
/// the value at either end, and `f(middle)` known.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Bracket<T> {
    pub(crate) outer: T,
    pub(crate) middle: T,
    pub(crate) far: T,
    pub(crate) middle_value: T,
}

/// Bracket a minimum of `line` from `x = 0` (value `origin_value`) and a first
/// trial at `x = step`.
///
/// This is ITK `PowellOptimizerv4::LineBracket`: the better of the two starting
/// points becomes the middle, and the far end grows from the other by the
/// golden ratio until the value there rises (no parabolic extrapolation,
/// unlike Numerical Recipes' `mnbrak`).
pub(crate) fn bracket_minimum<T, F>(
    origin_value: T,
    step: T,
    line: &mut F,
) -> Result<Bracket<T>, MinimizerError>
where
    T: ObjectiveScalar,
    F: FnMut(T) -> Result<T, MinimizerError>,
{
    let golden_ratio = <T as FloatElement>::from_f64((1.0 + 5.0_f64.sqrt()) / 2.0);
    let (mut outer, mut outer_value) = (T::ZERO, origin_value);
    let mut middle = step;
    let mut middle_value = line(middle)?;
    if middle_value >= outer_value {
        core::mem::swap(&mut outer, &mut middle);
        core::mem::swap(&mut outer_value, &mut middle_value);
    }
    let mut far = outer + golden_ratio * (middle - outer);
    let mut far_value = line(far)?;
    for _ in 0..MAX_BRACKET_EXPANSIONS {
        if far_value >= middle_value {
            break;
        }
        middle = far;
        middle_value = far_value;
        far = outer + golden_ratio * (middle - outer);
        far_value = line(far)?;
    }
    Ok(Bracket {
        outer,
        middle,
        far,
        middle_value,
    })
}

/// Brent's method inside a bracket: parabolic interpolation where it is
/// trustworthy, golden section where it is not.
///
/// This is ITK `PowellOptimizerv4::BracketedLineOptimize` (Brent 1973,
/// "Algorithms for Minimization without Derivatives", ch. 5). It stops when
/// the bracket half-width falls under `step_tolerance` or the relative test
/// `|x − mid| ≤ 2·tol₁ − (b − a)/2` with `tol₁ = step_tolerance·|x| + 10⁻²⁰`
/// holds, or after `max_iterations` evaluations. Returns the best abscissa and
/// its value.
pub(crate) fn brent<T, F>(
    bracket: Bracket<T>,
    step_tolerance: T,
    max_iterations: usize,
    line: &mut F,
) -> Result<(T, T), MinimizerError>
where
    T: ObjectiveScalar,
    F: FnMut(T) -> Result<T, MinimizerError>,
{
    let half = <T as FloatElement>::from_f64(0.5);
    let two = <T as FloatElement>::from_f64(2.0);
    let golden_section_ratio = <T as FloatElement>::from_f64((3.0 - 5.0_f64.sqrt()) / 2.0);
    let tiny = <T as FloatElement>::from_f64(1e-20);
    let (mut a, mut b) = if bracket.outer < bracket.far {
        (bracket.outer, bracket.far)
    } else {
        (bracket.far, bracket.outer)
    };
    let (mut x, mut w, mut v) = (bracket.middle, bracket.middle, bracket.middle);
    let (mut fx, mut fw, mut fv) = (
        bracket.middle_value,
        bracket.middle_value,
        bracket.middle_value,
    );
    for _ in 0..max_iterations {
        let middle_range = (a + b) * half;
        let tolerance1 = step_tolerance * x.abs_val() + tiny;
        let tolerance2 = two * tolerance1;
        if (x - middle_range).abs_val() <= tolerance2 - half * (b - a)
            || half * (b - a) < step_tolerance
        {
            break;
        }
        let mut new_step = golden_section_ratio * if x < middle_range { b - x } else { a - x };
        if (x - w).abs_val() >= tolerance1 {
            let t = (x - w) * (fx - fv);
            let mut q = (x - v) * (fx - fw);
            let mut p = (x - v) * q - (x - w) * t;
            q = two * (q - t);
            if q > T::ZERO {
                p = T::ZERO - p;
            } else {
                q = T::ZERO - q;
            }
            if p.abs_val() < (new_step * q).abs_val()
                && p > q * (a - x + two * tolerance1)
                && p < q * (b - x - two * tolerance1)
            {
                new_step = p / q;
            }
        }
        if new_step.abs_val() < tolerance1 {
            new_step = if new_step > T::ZERO {
                tolerance1
            } else {
                T::ZERO - tolerance1
            };
        }
        let t = x + new_step;
        let ft = line(t)?;
        if ft <= fx {
            if t < x {
                b = x;
            } else {
                a = x;
            }
            (v, w, x) = (w, x, t);
            (fv, fw, fx) = (fw, fx, ft);
        } else {
            if t < x {
                a = t;
            } else {
                b = t;
            }
            if ft <= fw || w == x {
                (v, w) = (w, t);
                (fv, fw) = (fw, ft);
            } else if ft <= fv || v == x || v == w {
                v = t;
                fv = ft;
            }
        }
    }
    Ok((x, fx))
}

/// Golden-section search for the abscissa minimizing `line` in `[lower,
/// upper]`, starting from the interior point `middle`.
///
/// This is ITK `GradientDescentLineSearchOptimizerv4::GoldenSectionSearch`
/// (Kiefer 1953), made iterative: it stops when `|upper − lower| <
/// epsilon·(|middle| + |x|)` or after `max_iterations` probes and returns the
/// midpoint of the final interval. `middle_value` is `f(middle)` when the
/// caller already knows it. A rejected probe (`+∞`) narrows the interval like
/// any worse value, where ITK would re-centre on it.
pub(crate) fn golden_section<T, F>(
    [mut lower, mut middle, mut upper]: [T; 3],
    mut middle_value: Option<T>,
    epsilon: T,
    max_iterations: usize,
    line: &mut F,
) -> Result<T, MinimizerError>
where
    T: ObjectiveScalar,
    F: FnMut(T) -> Result<T, MinimizerError>,
{
    let resphi = <T as FloatElement>::from_f64((3.0 - 5.0_f64.sqrt()) / 2.0);
    let two = <T as FloatElement>::from_f64(2.0);
    // ITK counts a probe before testing `iterations > maximum`, so it takes
    // `maximum + 1` probes; the inclusive range keeps that count.
    for _ in 0..=max_iterations {
        let upper_wider = upper - middle > middle - lower;
        let x = if upper_wider {
            middle + resphi * (upper - middle)
        } else {
            middle - resphi * (middle - lower)
        };
        if (upper - lower).abs_val() < epsilon * (middle.abs_val() + x.abs_val()) {
            break;
        }
        let value_at_x = line(x)?;
        let value_at_middle = match middle_value {
            Some(value) => value,
            None => line(middle)?,
        };
        if value_at_x < value_at_middle {
            if upper_wider {
                lower = middle;
            } else {
                upper = middle;
            }
            middle = x;
            middle_value = Some(value_at_x);
        } else {
            if upper_wider {
                upper = x;
            } else {
                lower = x;
            }
            middle_value = Some(value_at_middle);
        }
    }
    Ok((upper + lower) / two)
}
