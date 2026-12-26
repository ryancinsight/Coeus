//! Dense local model shared by single fits and every member of a batch.

use coeus_core::FloatElement;
use leto::{Array1, Array2};
use leto_ops::qr_decompose;

use super::{LeastSquaresScalar, SolverError};
use crate::dense::dot;

/// The undamped, unscaled Jacobian remains available at the reported point.
/// Only the augmented system is rescaled, never the problem's derivatives.
pub(super) struct Model<T> {
    pub jacobian: Vec<T>,
    pub gradient: Vec<T>,
    scale: Vec<T>,
    augmented: Array2<T>,
    rhs: Array1<T>,
    solution: Array1<T>,
}

impl<T: LeastSquaresScalar> Model<T> {
    pub fn new(m: usize, n: usize) -> Result<Self, SolverError> {
        let rows = m.checked_add(n).ok_or(SolverError::Singular)?;
        rows.checked_mul(n.max(1))
            .and_then(|len| std::alloc::Layout::array::<T>(len).ok())
            .ok_or(SolverError::Singular)?;
        Ok(Self {
            jacobian: vec![T::ZERO; m * n],
            gradient: vec![T::ZERO; n],
            scale: vec![T::ZERO; n],
            augmented: Array2::from_elem([rows, n], T::ZERO),
            rhs: Array1::from_elem([rows], T::ZERO),
            solution: Array1::from_elem([n], T::ZERO),
        })
    }

    pub fn update_gradient(&mut self, r: &[T]) {
        self.gradient.fill(T::ZERO);
        for (row, &value) in self.jacobian.chunks_exact(self.gradient.len()).zip(r) {
            for (g, &a) in self.gradient.iter_mut().zip(row) {
                *g += a * value;
            }
        }
    }

    /// Recompute D only at accepted points. Start from d_j = ||J_j||,
    /// then temper steps in parameters with small relative influence
    /// e_j = |p_j| d_j. The second term penalizes a fractional change
    /// measured against max(e)/sqrt(n), splitting that budget across n
    /// coordinates. Limit the penalty to six times the column norm so
    /// near-zero parameters can still move. No historical maximum sticks.
    pub fn prepare(&mut self, p: &[T], r: &[T]) -> Result<(), SolverError> {
        let n = p.len();
        let mut largest = T::ZERO;
        for (k, d) in self.scale.iter_mut().enumerate() {
            let column = self.jacobian[k..].iter().step_by(n);
            let peak = column
                .clone()
                .fold(T::ZERO, |a, &x| a.max_scalar(x.abs_val()));
            if peak == T::ZERO {
                *d = T::ZERO;
                continue;
            }
            // Scale before squaring, even when JᵀJ would overflow or underflow.
            let sum = column.fold(T::ZERO, |sum, &x| {
                let y = x / peak;
                sum + y * y
            });
            *d = peak * sum.sqrt_val();
            largest = largest.max_scalar(*d * p[k].abs_val());
        }
        let target = largest / <T as FloatElement>::from_f64(n as f64).sqrt_val();
        let cap = <T as FloatElement>::from_f64(6.);
        for (d, &value) in self.scale.iter_mut().zip(p) {
            if *d == T::ZERO {
                *d = T::ONE;
            } else if target > T::ZERO {
                let influence = *d * value.abs_val();
                let factor = if influence <= target / cap {
                    cap
                } else {
                    let ratio = target / influence;
                    (T::ONE + ratio * ratio).sqrt_val().min_scalar(cap)
                };
                *d *= factor;
            }
            if !d.is_finite() {
                return Err(SolverError::Singular);
            }
        }
        let a = self.augmented.as_slice_mut().expect("dense");
        for (row, src) in a.chunks_exact_mut(n).zip(self.jacobian.chunks_exact(n)) {
            for ((slot, &j), &d) in row.iter_mut().zip(src).zip(&self.scale) {
                *slot = j / d;
            }
        }
        for (slot, &value) in self.rhs.as_slice_mut().expect("dense").iter_mut().zip(r) {
            *slot = -value;
        }
        Ok(())
    }

    /// Solve min ||[J D⁻¹; √λ I] z - [-r; 0]|| by QR.
    /// The identity rows keep even locally inactive columns independent.
    pub fn trial(&mut self, lambda: T, p: &[T], out: &mut [T]) -> Option<T> {
        let n = p.len();
        let a = self.augmented.as_slice_mut()?;
        let design = &a[..self.jacobian.len()];
        if n != 2
            || !two_columns(
                design,
                self.rhs.as_slice()?,
                lambda,
                self.solution.as_slice_mut()?,
            )
        {
            let diagonal = lambda.sqrt_val();
            for i in 0..n {
                a[self.jacobian.len() + i * n + i] = diagonal;
            }
            let qr = qr_decompose(&self.augmented.view()).ok()?;
            qr.solve_least_squares_into(&self.rhs.view(), &mut self.solution.view_mut())
                .ok()?;
        }
        let z = self.solution.as_slice()?;
        for i in 0..n {
            out[i] = p[i] + z[i] / self.scale[i];
            if !out[i].is_finite() {
                return None;
            }
        }
        // Twice the predicted decrease of the *undamped* quadratic.
        // The optimality equation gives ||Jδ||² + 2λ||z||², avoiding
        // subtraction of two nearly equal model costs.
        let mut predicted = (lambda + lambda) * dot(z, z);
        for row in self.augmented.as_slice()?[..self.jacobian.len()].chunks_exact(n) {
            let projection = dot(row, z);
            predicted += projection * projection;
        }
        (predicted > T::ZERO && predicted.is_finite()).then_some(predicted)
    }

    pub fn small_step(&self, p: &[T], tolerance: T) -> bool {
        let z = self.solution.as_slice().expect("dense");
        let norm = p.iter().zip(&self.scale).fold(T::ZERO, |sum, (&x, &d)| {
            let v = d * x;
            sum + v * v
        });
        norm.is_finite() && dot(z, z).sqrt_val() <= tolerance * (norm.sqrt_val() + tolerance)
    }
}

/// Allocation-free thin QR for well-separated pairs, the common batch
/// shape. For augmented columns a,b use the orthogonal basis a, b-h*a
/// where h = (aᵀb)/(aᵀa). Accumulate the second vector explicitly, including
/// its damping rows. Subtracting squared column norms would lose precision.
/// Fall back to Householder QR if the columns are nearly parallel
/// (second column loses more than half its length on projection).
fn two_columns<T: LeastSquaresScalar>(design: &[T], rhs: &[T], lambda: T, out: &mut [T]) -> bool {
    let mut aa = lambda;
    let mut ab = T::ZERO;
    let mut bb = lambda;
    let mut ay = T::ZERO;
    for (row, &y) in design.chunks_exact(2).zip(rhs) {
        aa += row[0] * row[0];
        ab += row[0] * row[1];
        bb += row[1] * row[1];
        ay += row[0] * y;
    }
    let h = ab / aa;
    let mut vv = lambda * (T::ONE + h * h);
    let mut vy = T::ZERO;
    for (row, &y) in design.chunks_exact(2).zip(rhs) {
        let v = row[1] - h * row[0];
        vv += v * v;
        vy += v * y;
    }
    if vv < bb * <T as FloatElement>::from_f64(0.25) {
        return false;
    }
    out[1] = vy / vv;
    out[0] = ay / aa - h * out[1];
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn separated_pair_matches_augmented_householder_and_parallel_pair_defers() {
        let design = [1., -0.4, 0.3, 0.7, 0.2, 0.5, -0.4, 0.6];
        let rhs = Array1::from_shape_vec([6], vec![1., -3., 2., 0.4, 0., 0.]).expect("six rows");
        let mut pair = [0.; 2];
        for lambda in [1e-14_f64, 0.001, 1., 1e4] {
            let mut augmented = design.to_vec();
            augmented.extend([lambda.sqrt(), 0., 0., lambda.sqrt()]);
            let matrix = Array2::from_shape_vec([6, 2], augmented).expect("augmented pair");
            let oracle = qr_decompose(&matrix.view())
                .expect("QR")
                .solve_least_squares(&rhs.view())
                .expect("unique step");
            assert!(two_columns(
                &design,
                rhs.as_slice().expect("dense"),
                lambda,
                &mut pair
            ));
            for (value, expected) in pair.iter().zip(oracle.as_slice().expect("dense")) {
                assert!((value - expected).abs() <= 64. * f64::EPSILON * expected.abs().max(1.));
            }
        }
        assert!(!two_columns(
            &[1., 1., 1., 1. + 1e-10],
            &[1., -1.],
            1e-12,
            &mut pair
        ));
    }
}
