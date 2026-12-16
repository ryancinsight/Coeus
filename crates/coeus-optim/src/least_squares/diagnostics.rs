//! Undamped, opt-in identifiability diagnostics for least-squares models.

use leto::{Array2, LetoError};
use leto_ops::{matrix_rank_diagnostics, MatrixRankDiagnostics, RealScalar};

use super::{LeastSquaresProblem, LeastSquaresScalar, ProblemError};

/// Failure to evaluate an undamped least-squares design or Jacobian.
#[derive(Debug, thiserror::Error)]
pub enum DesignDiagnosticError {
    /// Wrong parameter count or unrepresentable matrix extent.
    #[error("invalid least-squares diagnostic dimensions")]
    Dimensions,
    /// Model evaluation failed.
    #[error(transparent)]
    Problem(#[from] ProblemError),
    /// Matrix construction or SVD failed.
    #[error(transparent)]
    Matrix(#[from] LetoError),
}

/// Diagnose a known design matrix, consuming row-major storage.
///
/// The caller supplies dimensionless or otherwise meaningfully scaled columns.
/// This operation is independent of the optimiser's termination criterion.
///
/// # Errors
/// Invalid dimensions, tolerance, nonfinite input or SVD failure.
pub fn diagnose_design<T: RealScalar>(
    rows: usize,
    columns: usize,
    row_major: Vec<T>,
    relative_tolerance: T,
) -> Result<MatrixRankDiagnostics<T>, DesignDiagnosticError> {
    if rows == 0 || columns == 0 || rows.checked_mul(columns) != Some(row_major.len()) {
        return Err(DesignDiagnosticError::Dimensions);
    }
    let matrix = Array2::from_shape_vec([rows, columns], row_major)?;
    Ok(matrix_rank_diagnostics(&matrix.view(), relative_tolerance)?)
}

/// Evaluate and diagnose the *undamped* local Jacobian at supplied parameters.
///
/// This is a local numerical identifiability diagnostic, not a proof of global
/// uniqueness. Parameter scaling is the caller's responsibility. Call with
/// the final report's parameters when appropriate; there is no automatic SVD
/// in the LM hot path.
///
/// # Errors
/// Invalid dimensions/tolerance, failed model evaluation, or failed SVD.
pub fn diagnose_jacobian<T: LeastSquaresScalar, P: LeastSquaresProblem<T>>(
    problem: &P,
    parameters: &[T],
    relative_tolerance: T,
) -> Result<MatrixRankDiagnostics<T>, DesignDiagnosticError> {
    let rows = problem.residual_count();
    let columns = problem.parameter_count();
    if parameters.len() != columns || rows == 0 || columns == 0 {
        return Err(DesignDiagnosticError::Dimensions);
    }
    let len = rows
        .checked_mul(columns)
        .ok_or(DesignDiagnosticError::Dimensions)?;
    let mut values = vec![T::ZERO; len];
    problem.jacobian(parameters, &mut values)?;
    diagnose_design(rows, columns, values, relative_tolerance)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Ambiguous;
    impl LeastSquaresProblem<f64> for Ambiguous {
        fn residual_count(&self) -> usize {
            2
        }
        fn parameter_count(&self) -> usize {
            2
        }
        fn residuals(&self, p: &[f64], out: &mut [f64]) -> Result<(), ProblemError> {
            out.copy_from_slice(&[p[0] + p[1] - 1.0, 2.0 * (p[0] + p[1] - 1.0)]);
            Ok(())
        }
        fn jacobian(&self, _: &[f64], out: &mut [f64]) -> Result<(), ProblemError> {
            out.copy_from_slice(&[1.0, 1.0, 2.0, 2.0]);
            Ok(())
        }
    }

    #[test]
    fn stationary_does_not_mean_identified() -> Result<(), Box<dyn std::error::Error>> {
        let report = super::super::levenberg_marquardt(
            &Ambiguous,
            &[0.5, 0.5],
            &super::super::LevenbergMarquardtConfig::default(),
        )?;
        assert!(report.termination.is_converged());
        let diagnostic = diagnose_jacobian(&Ambiguous, &report.parameters, 1e-9)?;
        assert_eq!(diagnostic.rank, 1);
        assert!(diagnostic.condition_number.is_none());
        Ok(())
    }
}
