//! Python bindings for the tracked 1-D/2-D DCT-II/DCT-III/DST-II/DST-III
//! family and their `(2/N)`-scaled inverses.
//!
//! Conventions (documented, not SciPy claims): `dct2` is the undoubled
//! textbook kernel `Σ x[n]·cos(πk(2n+1)/2N)` — half of SciPy's unnormalized
//! `dct(type=2)`; `dct3` halves the zero lane — matching SciPy's
//! unnormalized `dct(type=3)`; DSTs derive from DCTs by reversal and
//! alternating negation. Inverses are the `(2/N)`-scaled siblings
//! (`idct2 = (2/N)·dct3`, `idct3 = (2/N)·dct2`, same for DST).

use crate::tensor::PyTensor;
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;

macro_rules! dct_binding {
    ($fn_name:ident, $py_name:literal, $doc:literal, $rust_fn:path) => {
        #[doc = $doc]
        #[pyfunction]
        #[pyo3(name = $py_name)]
        pub fn $fn_name(input: &PyTensor, py: Python<'_>) -> PyResult<PyTensor> {
            let inner = py
                .allow_threads(|| $rust_fn(&input.inner))
                .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
            Ok(PyTensor::from_var(inner))
        }
    };
}

dct_binding!(
    dct_1d,
    "dct",
    "Tracked 1-D DCT-II (undoubled textbook kernel; half of SciPy's unnormalized `dct(type=2)`).",
    coeus_fft::dct2_var
);
dct_binding!(
    dct3_1d,
    "dct3",
    "Tracked 1-D DCT-III (halved-zero convention).",
    coeus_fft::dct3_var
);
dct_binding!(
    idct_1d,
    "idct",
    "Tracked 1-D inverse DCT-II (`(2/N)`-scaled DCT-III).",
    coeus_fft::idct2_var
);
dct_binding!(
    idct3_1d,
    "idct3",
    "Tracked 1-D inverse DCT-III (`(2/N)`-scaled DCT-II).",
    coeus_fft::idct3_var
);
dct_binding!(
    dst_1d,
    "dst",
    "Tracked 1-D DST-II (via reversal + alternating negation of DCT-II).",
    coeus_fft::dst2_var
);
dct_binding!(dst3_1d, "dst3", "Tracked 1-D DST-III.", coeus_fft::dst3_var);
dct_binding!(
    idst_1d,
    "idst",
    "Tracked 1-D inverse DST-II (`(2/N)`-scaled DST-III).",
    coeus_fft::idst2_var
);
dct_binding!(
    idst3_1d,
    "idst3",
    "Tracked 1-D inverse DST-III (`(2/N)`-scaled DST-II).",
    coeus_fft::idst3_var
);
dct_binding!(
    dct2_2d,
    "dct2",
    "Tracked separable 2-D DCT-II.",
    coeus_fft::dct2_2d_var
);
dct_binding!(
    dct3_2d,
    "dct3_2d",
    "Tracked separable 2-D DCT-III.",
    coeus_fft::dct3_2d_var
);
dct_binding!(
    idct2_2d,
    "idct2",
    "Tracked separable 2-D inverse DCT-II.",
    coeus_fft::idct2_2d_var
);
dct_binding!(
    idct3_2d,
    "idct3_2d",
    "Tracked separable 2-D inverse DCT-III.",
    coeus_fft::idct3_2d_var
);
dct_binding!(
    dst2_2d,
    "dst2",
    "Tracked separable 2-D DST-II.",
    coeus_fft::dst2_2d_var
);
dct_binding!(
    dst3_2d,
    "dst3_2d",
    "Tracked separable 2-D DST-III.",
    coeus_fft::dst3_2d_var
);
dct_binding!(
    idst2_2d,
    "idst2",
    "Tracked separable 2-D inverse DST-II.",
    coeus_fft::idst2_2d_var
);
dct_binding!(
    idst3_2d,
    "idst3_2d",
    "Tracked separable 2-D inverse DST-III.",
    coeus_fft::idst3_2d_var
);
dct_binding!(
    dct2_3d,
    "dct2_3d",
    "Tracked separable 3-D DCT-II.",
    coeus_fft::dct2_3d_var
);
dct_binding!(
    dct3_3d,
    "dct3_3d",
    "Tracked separable 3-D DCT-III.",
    coeus_fft::dct3_3d_var
);
dct_binding!(
    idct2_3d,
    "idct2_3d",
    "Tracked separable 3-D inverse DCT-II.",
    coeus_fft::idct2_3d_var
);
dct_binding!(
    idct3_3d,
    "idct3_3d",
    "Tracked separable 3-D inverse DCT-III.",
    coeus_fft::idct3_3d_var
);
dct_binding!(
    dst2_3d,
    "dst2_3d",
    "Tracked separable 3-D DST-II.",
    coeus_fft::dst2_3d_var
);
dct_binding!(
    dst3_3d,
    "dst3_3d",
    "Tracked separable 3-D DST-III.",
    coeus_fft::dst3_3d_var
);
dct_binding!(
    idst2_3d,
    "idst2_3d",
    "Tracked separable 3-D inverse DST-II.",
    coeus_fft::idst2_3d_var
);
dct_binding!(
    idst3_3d,
    "idst3_3d",
    "Tracked separable 3-D inverse DST-III.",
    coeus_fft::idst3_3d_var
);
