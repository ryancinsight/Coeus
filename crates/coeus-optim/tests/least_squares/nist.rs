//! NIST StRD nonlinear regression, original observations and both published starts.
//! https://www.itl.nist.gov/div898/strd/nls/data/LINKS/DATA/MGH10.dat
//! https://www.itl.nist.gov/div898/strd/nls/data/LINKS/DATA/Misra1a.dat

use coeus_optim::{LeastSquaresProblem, ProblemError};

pub struct Meyer;

const Y: [f64; 16] = [
    34780., 28610., 23650., 19630., 16370., 13720., 11540., 9744., 8261., 7030., 6005., 5147.,
    4427., 3820., 3307., 2872.,
];

impl LeastSquaresProblem<f64> for Meyer {
    fn parameter_count(&self) -> usize {
        3
    }
    fn residual_count(&self) -> usize {
        Y.len()
    }
    fn residuals(&self, p: &[f64], r: &mut [f64]) -> Result<(), ProblemError> {
        for (i, out) in r.iter_mut().enumerate() {
            let x = 50. + 5. * i as f64;
            *out = p[0] * (p[1] / (x + p[2])).exp() - Y[i];
        }
        Ok(())
    }
    fn jacobian(&self, p: &[f64], j: &mut [f64]) -> Result<(), ProblemError> {
        for (i, row) in j.chunks_exact_mut(3).enumerate() {
            let z = 50. + 5. * i as f64 + p[2];
            let e = (p[1] / z).exp();
            row.copy_from_slice(&[e, p[0] * e / z, -p[0] * e * p[1] / (z * z)]);
        }
        Ok(())
    }
}

pub struct Misra;

const DATA: [(f64, f64); 14] = [
    (77.6, 10.07),
    (114.9, 14.73),
    (141.1, 17.94),
    (190.8, 23.93),
    (239.9, 29.61),
    (289., 35.18),
    (332.8, 40.02),
    (378.4, 44.82),
    (434.8, 50.76),
    (477.3, 55.05),
    (536.8, 61.01),
    (593.1, 66.40),
    (689.1, 75.47),
    (760., 81.78),
];

impl LeastSquaresProblem<f64> for Misra {
    fn parameter_count(&self) -> usize {
        2
    }
    fn residual_count(&self) -> usize {
        DATA.len()
    }
    fn residuals(&self, p: &[f64], r: &mut [f64]) -> Result<(), ProblemError> {
        for (out, (x, y)) in r.iter_mut().zip(DATA) {
            *out = p[0] * (1. - (-p[1] * x).exp()) - y;
        }
        Ok(())
    }
    fn jacobian(&self, p: &[f64], j: &mut [f64]) -> Result<(), ProblemError> {
        for (row, (x, _)) in j.chunks_exact_mut(2).zip(DATA) {
            let e = (-p[1] * x).exp();
            row.copy_from_slice(&[1. - e, p[0] * x * e]);
        }
        Ok(())
    }
}
