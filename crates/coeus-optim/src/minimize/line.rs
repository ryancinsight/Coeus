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
