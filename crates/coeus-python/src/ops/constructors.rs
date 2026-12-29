use crate::{error::map_backend_error, init::map_initialization_error, tensor::PyTensor};
use coeus_autograd::Var;
use coeus_core::{BackendError, MoiraiBackend};
use coeus_tensor::Tensor;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use tyche_core::{Counter, Seed, SplitMix64, UserDomain};

const PY_RANDINT_DOMAIN_TAG: u64 = u64::from_le_bytes(*b"cpyrint1");
const PY_BERNOULLI_DOMAIN_TAG: u64 = u64::from_le_bytes(*b"cpybern1");
type PyRandIntStream = Counter<UserDomain<PY_RANDINT_DOMAIN_TAG>, SplitMix64>;
type PyBernoulliStream = Counter<UserDomain<PY_BERNOULLI_DOMAIN_TAG>, SplitMix64>;

fn time_seed(fallback: u64, salt: u64) -> u64 {
    use std::time::{SystemTime, UNIX_EPOCH};
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64 ^ salt)
        .unwrap_or(fallback)
}

fn unbiased_u64(seed: Seed, sample: u64, range: u64) -> u64 {
    let zone = u64::MAX - (u64::MAX % range);
    let mut draw = 0_u64;
    loop {
        let word = PyRandIntStream::word(seed, sample, draw);
        if word < zone {
            return word % range;
        }
        draw = draw.wrapping_add(1);
    }
}

fn create_tensor(
    tensor: Result<Tensor<f64, MoiraiBackend>, BackendError>,
    requires_grad: bool,
) -> PyResult<PyTensor> {
    let tensor = tensor.map_err(map_backend_error)?;
    Var::new(tensor, requires_grad)
        .map(PyTensor::from_var)
        .map_err(map_backend_error)
}

#[pyfunction]
#[pyo3(signature = (shape, requires_grad = false))]
pub fn zeros(shape: Vec<usize>, requires_grad: bool) -> PyResult<PyTensor> {
    create_tensor(Tensor::<f64, MoiraiBackend>::zeros(shape), requires_grad)
}

#[pyfunction]
#[pyo3(signature = (shape, requires_grad = false))]
pub fn ones(shape: Vec<usize>, requires_grad: bool) -> PyResult<PyTensor> {
    create_tensor(Tensor::<f64, MoiraiBackend>::ones(shape), requires_grad)
}

#[pyfunction]
#[pyo3(signature = (shape, value, requires_grad = false))]
pub fn full(shape: Vec<usize>, value: f64, requires_grad: bool) -> PyResult<PyTensor> {
    let backend = MoiraiBackend::new();
    create_tensor(
        Tensor::<f64, MoiraiBackend>::full_on(shape, value, &backend),
        requires_grad,
    )
}

#[pyfunction]
#[pyo3(signature = (start, end, step = 1.0))]
pub fn arange(start: f64, end: f64, step: f64) -> PyResult<PyTensor> {
    let n = ((end - start) / step).ceil() as usize;
    let data: Vec<f64> = (0..n).map(|i| start + i as f64 * step).collect();
    create_tensor(Tensor::from_slice(vec![n], &data), false)
}

#[pyfunction]
pub fn linspace(start: f64, end: f64, steps: usize) -> PyResult<PyTensor> {
    create_tensor(
        Tensor::<f64, MoiraiBackend>::linspace(start, end, steps),
        false,
    )
}

#[pyfunction]
#[pyo3(signature = (start, end, steps, base = 10.0))]
pub fn logspace(start: f64, end: f64, steps: usize, base: f64) -> PyResult<PyTensor> {
    create_tensor(
        Tensor::<f64, MoiraiBackend>::logspace(start, end, steps, base),
        false,
    )
}

#[pyfunction]
pub fn geomspace(start: f64, end: f64, steps: usize) -> PyResult<PyTensor> {
    if start == 0.0 || end == 0.0 {
        return Err(PyValueError::new_err(
            "geomspace requires non-zero start/end",
        ));
    }
    if start.signum() != end.signum() {
        return Err(PyValueError::new_err(
            "geomspace requires start/end to have the same sign",
        ));
    }
    create_tensor(
        Tensor::<f64, MoiraiBackend>::geomspace(start, end, steps),
        false,
    )
}

#[pyfunction]
#[pyo3(signature = (shape, requires_grad = false))]
pub fn randn(shape: Vec<usize>, requires_grad: bool) -> PyResult<PyTensor> {
    let seed = time_seed(12345, 0x2d35_8b72_a4c9_6e1d);
    let zeros_t = Tensor::<f64, MoiraiBackend>::zeros(shape).map_err(map_backend_error)?;
    let mut v = Var::new(zeros_t, requires_grad).map_err(map_backend_error)?;
    coeus_nn::init::normal_with_seed(&mut v, 0.0, 1.0, seed).map_err(map_initialization_error)?;
    Ok(PyTensor { inner: v })
}

#[pyfunction]
#[pyo3(signature = (input, requires_grad = false))]
pub fn zeros_like(input: &PyTensor, requires_grad: bool) -> PyResult<PyTensor> {
    create_tensor(
        Tensor::<f64, MoiraiBackend>::zeros(input.inner.tensor.shape().to_vec()),
        requires_grad,
    )
}

#[pyfunction]
#[pyo3(signature = (input, requires_grad = false))]
pub fn ones_like(input: &PyTensor, requires_grad: bool) -> PyResult<PyTensor> {
    create_tensor(
        Tensor::<f64, MoiraiBackend>::ones(input.inner.tensor.shape().to_vec()),
        requires_grad,
    )
}

#[pyfunction]
#[pyo3(signature = (n, requires_grad = false))]
pub fn eye(n: usize, requires_grad: bool) -> PyResult<PyTensor> {
    let backend = MoiraiBackend::new();
    create_tensor(
        Tensor::<f64, MoiraiBackend>::eye_on(n, &backend),
        requires_grad,
    )
}

/// Uniform random tensor in `[0, 1)`.
///
/// Equivalent to `torch.rand(shape)`.
#[pyfunction]
#[pyo3(signature = (shape, requires_grad = false))]
pub fn rand(shape: Vec<usize>, requires_grad: bool) -> PyResult<PyTensor> {
    let seed = time_seed(54321, 0x9e37_79b9_7f4a_7c15);
    let zeros_t = Tensor::<f64, MoiraiBackend>::zeros(shape).map_err(map_backend_error)?;
    let mut v = Var::new(zeros_t, requires_grad).map_err(map_backend_error)?;
    coeus_nn::init::uniform_with_seed(&mut v, 0.0, 1.0, seed).map_err(map_initialization_error)?;
    Ok(PyTensor { inner: v })
}

/// Random integer tensor in `[low, high)` stored as f64.
///
/// Equivalent to `torch.randint(low, high, shape)`.
#[pyfunction]
#[pyo3(signature = (low, high, shape, requires_grad = false))]
pub fn randint(low: i64, high: i64, shape: Vec<usize>, requires_grad: bool) -> PyResult<PyTensor> {
    if high <= low {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "randint: high ({high}) must be greater than low ({low})"
        )));
    }
    let seed = Seed::new(time_seed(99991, 0x6c62_272e_07bb_0142));
    let numel: usize = shape.iter().product();
    let range = high.abs_diff(low);
    let data: Vec<f64> = (0..numel)
        .map(|idx| {
            let offset = unbiased_u64(seed, idx as u64, range);
            let v = low.wrapping_add_unsigned(offset);
            v as f64
        })
        .collect();
    create_tensor(Tensor::from_slice(shape, &data), requires_grad)
}

/// Bernoulli random tensor: each element is 1.0 with probability `p`.
///
/// Equivalent to `torch.bernoulli(torch.full(shape, p))`.
#[pyfunction]
#[pyo3(signature = (shape, p = 0.5, requires_grad = false))]
pub fn bernoulli(shape: Vec<usize>, p: f64, requires_grad: bool) -> PyResult<PyTensor> {
    if !(0.0..=1.0).contains(&p) {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "bernoulli: p must be in [0, 1], got {p}"
        )));
    }
    let seed = Seed::new(time_seed(77777, 0xdead_beef_cafe_1234));
    let numel: usize = shape.iter().product();
    let data: Vec<f64> = (0..numel)
        .map(|idx| {
            let frac = PyBernoulliStream::unit::<f64>(seed, idx as u64, 0);
            if frac < p {
                1.0
            } else {
                0.0
            }
        })
        .collect();
    create_tensor(Tensor::from_slice(shape, &data), requires_grad)
}
