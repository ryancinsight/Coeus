use crate::tensor::PyTensor;
use coeus_core::Complex;
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;

/// Python-exposed complex tensor returned by FFT operations.
#[pyclass(name = "ComplexTensor")]
#[derive(Clone)]
pub struct PyComplexTensor {
    pub(crate) inner: coeus_autograd::Var<Complex<f64>>,
}

#[pymethods]
impl PyComplexTensor {
    #[getter]
    fn shape(&self) -> Vec<usize> {
        self.inner.tensor.shape().to_vec()
    }

    #[getter]
    fn data(&self) -> PyResult<Vec<(f64, f64)>> {
        Ok(self
            .inner
            .tensor
            .to_contiguous()
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))?
            .as_slice()
            .iter()
            .map(|c| (c.re, c.im))
            .collect())
    }

    #[getter]
    fn real(&self) -> PyResult<Vec<f64>> {
        Ok(self
            .inner
            .tensor
            .to_contiguous()
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))?
            .as_slice()
            .iter()
            .map(|c| c.re)
            .collect())
    }

    #[getter]
    fn imag(&self) -> PyResult<Vec<f64>> {
        Ok(self
            .inner
            .tensor
            .to_contiguous()
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))?
            .as_slice()
            .iter()
            .map(|c| c.im)
            .collect())
    }

    fn __repr__(&self) -> String {
        format!("ComplexTensor(shape={:?})", self.shape())
    }
}

/// Apollo-backed 1-D FFT.
#[pyfunction]
#[pyo3(name = "fft")]
pub fn fft_1d(input: &PyTensor, py: Python<'_>) -> PyResult<PyComplexTensor> {
    let inner = py
        .allow_threads(|| coeus_fft::fft_1d_var(&input.inner))
        .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
    Ok(PyComplexTensor { inner })
}

/// Apollo-backed 1-D inverse FFT.
#[pyfunction]
#[pyo3(name = "ifft")]
pub fn ifft_1d(input: &PyComplexTensor, py: Python<'_>) -> PyResult<PyTensor> {
    let inner = py
        .allow_threads(|| coeus_fft::ifft_1d_var(&input.inner))
        .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
    Ok(PyTensor::from_var(inner))
}

/// Sum of squared FFT magnitudes with gradient to the real input.
#[pyfunction]
#[pyo3(name = "fft_energy")]
pub fn fft_energy(input: &PyTensor, py: Python<'_>) -> PyResult<PyTensor> {
    let inner = py
        .allow_threads(|| coeus_fft::fft_energy(&input.inner))
        .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
    Ok(PyTensor::from_var(inner))
}

/// Apollo-backed 2-D FFT.
#[pyfunction]
#[pyo3(name = "fft2")]
pub fn fft_2d(input: &PyTensor, py: Python<'_>) -> PyResult<PyComplexTensor> {
    let inner = py
        .allow_threads(|| coeus_fft::fft_2d_var(&input.inner))
        .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
    Ok(PyComplexTensor { inner })
}

/// Apollo-backed 2-D inverse FFT.
#[pyfunction]
#[pyo3(name = "ifft2")]
pub fn ifft_2d(input: &PyComplexTensor, py: Python<'_>) -> PyResult<PyTensor> {
    let inner = py
        .allow_threads(|| coeus_fft::ifft_2d_var(&input.inner))
        .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
    Ok(PyTensor::from_var(inner))
}

/// Apollo-backed 3-D FFT.
#[pyfunction]
#[pyo3(name = "fft3")]
pub fn fft_3d(input: &PyTensor, py: Python<'_>) -> PyResult<PyComplexTensor> {
    let inner = py
        .allow_threads(|| coeus_fft::fft_3d_var(&input.inner))
        .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
    Ok(PyComplexTensor { inner })
}

/// Apollo-backed 3-D inverse FFT.
#[pyfunction]
#[pyo3(name = "ifft3")]
pub fn ifft_3d(input: &PyComplexTensor, py: Python<'_>) -> PyResult<PyTensor> {
    let inner = py
        .allow_threads(|| coeus_fft::ifft_3d_var(&input.inner))
        .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
    Ok(PyTensor::from_var(inner))
}

/// Apollo-backed 1-D half-spectrum forward FFT.
#[pyfunction]
#[pyo3(name = "rfft")]
pub fn rfft_1d(input: &PyTensor, py: Python<'_>) -> PyResult<PyComplexTensor> {
    let inner = py
        .allow_threads(|| coeus_fft::rfft_1d_var(&input.inner))
        .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
    Ok(PyComplexTensor { inner })
}

/// Apollo-backed 1-D half-spectrum inverse FFT.
///
/// The half spectrum (`n/2 + 1` bins) is parity-ambiguous, so the full
/// output length is required explicitly (mirrors `torch.fft.irfft(n=..)`).
#[pyfunction]
#[pyo3(name = "irfft")]
pub fn irfft_1d(input: &PyComplexTensor, n: usize, py: Python<'_>) -> PyResult<PyTensor> {
    let inner = py
        .allow_threads(|| coeus_fft::irfft_1d_var(&input.inner, n))
        .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
    Ok(PyTensor::from_var(inner))
}

/// Apollo-backed 2-D half-spectrum forward FFT.
#[pyfunction]
#[pyo3(name = "rfft2")]
pub fn rfft_2d(input: &PyTensor, py: Python<'_>) -> PyResult<PyComplexTensor> {
    let inner = py
        .allow_threads(|| coeus_fft::rfft_2d_var(&input.inner))
        .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
    Ok(PyComplexTensor { inner })
}

/// Apollo-backed 2-D half-spectrum inverse FFT.
///
/// The half spectrum `[nx, ny/2 + 1]` is parity-ambiguous, so the full
/// output shape is required explicitly (mirrors `torch.fft.irfft2(s, n=..)`).
#[pyfunction]
#[pyo3(name = "irfft2")]
pub fn irfft_2d(
    input: &PyComplexTensor,
    nx: usize,
    ny: usize,
    py: Python<'_>,
) -> PyResult<PyTensor> {
    let inner = py
        .allow_threads(|| coeus_fft::irfft_2d_var(&input.inner, nx, ny))
        .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
    Ok(PyTensor::from_var(inner))
}

/// Apollo-backed 3-D half-spectrum forward FFT.
#[pyfunction]
#[pyo3(name = "rfft3")]
pub fn rfft_3d(input: &PyTensor, py: Python<'_>) -> PyResult<PyComplexTensor> {
    let inner = py
        .allow_threads(|| coeus_fft::rfft_3d_var(&input.inner))
        .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
    Ok(PyComplexTensor { inner })
}

/// Apollo-backed 3-D half-spectrum inverse FFT.
///
/// The full output shape is required explicitly (mirrors
/// `torch.fft.irfftn(s, n=..)`).
#[pyfunction]
#[pyo3(name = "irfft3")]
pub fn irfft_3d(
    input: &PyComplexTensor,
    nx: usize,
    ny: usize,
    nz: usize,
    py: Python<'_>,
) -> PyResult<PyTensor> {
    let inner = py
        .allow_threads(|| coeus_fft::irfft_3d_var(&input.inner, nx, ny, nz))
        .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
    Ok(PyTensor::from_var(inner))
}
