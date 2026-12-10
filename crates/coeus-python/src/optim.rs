use crate::{error::map_backend_error, tensor::PyTensor};
use coeus_autograd::Parameter;
use pyo3::prelude::*;

type NamedPyParameter = (String, Py<PyTensor>);

fn split_parameters(
    py: Python<'_>,
    parameters: Vec<NamedPyParameter>,
) -> (
    Vec<Py<PyTensor>>,
    Vec<Parameter<f64, coeus_core::MoiraiBackend>>,
) {
    let mut python = Vec::with_capacity(parameters.len());
    let mut rust = Vec::with_capacity(parameters.len());
    for (name, parameter) in parameters {
        rust.push(Parameter::new(parameter.borrow(py).inner.clone(), name));
        python.push(parameter);
    }
    (python, rust)
}

fn sync_parameters(
    py: Python<'_>,
    python: &[Py<PyTensor>],
    rust: &[Parameter<f64, coeus_core::MoiraiBackend>],
) {
    for (parameter, source) in python.iter().zip(rust) {
        parameter.borrow_mut(py).inner.tensor = source.var.tensor.clone();
    }
}

/// Python-exposed SGD optimizer.
#[pyclass(name = "SGD")]
pub struct PySGD {
    /// Python-owned parameter tensors being optimized.
    pub params: Vec<Py<PyTensor>>,
    /// Underlying Rust SGD optimizer state.
    pub inner: coeus_optim::SGD<f64, coeus_core::MoiraiBackend>,
}

#[pymethods]
impl PySGD {
    #[new]
    #[pyo3(signature = (params, lr, momentum = 0.0))]
    /// Create an SGD optimizer over `params` with learning rate `lr` and optional `momentum`.
    pub fn new(
        py: Python<'_>,
        params: Vec<NamedPyParameter>,
        lr: f64,
        momentum: f64,
    ) -> PyResult<Self> {
        let (params, named) = split_parameters(py, params);
        Ok(Self {
            params,
            inner: coeus_optim::SGD::new(named, lr, momentum).map_err(map_backend_error)?,
        })
    }

    /// Perform a single optimization step.
    pub fn step(&mut self, py: Python<'_>) -> PyResult<()> {
        use coeus_optim::traits::Optimizer;
        let result = py.allow_threads(|| self.inner.step());
        sync_parameters(py, &self.params, &self.inner.params);
        result.map_err(map_backend_error)
    }

    /// Zero all parameter gradients.
    pub fn zero_grad(&mut self) -> PyResult<()> {
        use coeus_optim::traits::Optimizer;
        self.inner.zero_grad().map_err(map_backend_error)
    }

    /// Clip gradient norms across all parameters to `max_norm`.
    pub fn clip_grad_norm(&mut self, max_norm: f64) -> PyResult<f64> {
        use coeus_optim::traits::Optimizer;
        self.inner
            .clip_grad_norm(max_norm)
            .map_err(map_backend_error)
    }
}

/// Python-exposed Adam optimizer.
#[pyclass(name = "Adam")]
pub struct PyAdam {
    /// Python-owned parameter tensors being optimized.
    pub params: Vec<Py<PyTensor>>,
    /// Underlying Rust Adam optimizer state.
    pub inner: coeus_optim::Adam<f64, coeus_core::MoiraiBackend>,
}

#[pymethods]
impl PyAdam {
    #[new]
    #[pyo3(signature = (params, lr = 1e-3, beta1 = 0.9, beta2 = 0.999, eps = 1e-8))]
    /// Create an Adam optimizer over `params`.
    pub fn new(
        py: Python<'_>,
        params: Vec<NamedPyParameter>,
        lr: f64,
        beta1: f64,
        beta2: f64,
        eps: f64,
    ) -> PyResult<Self> {
        let (params, named) = split_parameters(py, params);
        Ok(Self {
            params,
            inner: coeus_optim::Adam::new(named, lr, beta1, beta2, eps)
                .map_err(map_backend_error)?,
        })
    }

    /// Perform a single optimization step.
    pub fn step(&mut self, py: Python<'_>) -> PyResult<()> {
        use coeus_optim::traits::Optimizer;
        let result = py.allow_threads(|| self.inner.step());
        sync_parameters(py, &self.params, &self.inner.params);
        result.map_err(map_backend_error)
    }

    /// Zero all parameter gradients.
    pub fn zero_grad(&mut self) -> PyResult<()> {
        use coeus_optim::traits::Optimizer;
        self.inner.zero_grad().map_err(map_backend_error)
    }

    /// Clip gradient norms across all parameters to `max_norm`.
    pub fn clip_grad_norm(&mut self, max_norm: f64) -> PyResult<f64> {
        use coeus_optim::traits::Optimizer;
        self.inner
            .clip_grad_norm(max_norm)
            .map_err(map_backend_error)
    }
}

/// Python-exposed RMSProp optimizer.
#[pyclass(name = "RMSProp")]
pub struct PyRMSProp {
    /// Python-owned parameter tensors being optimized.
    pub params: Vec<Py<PyTensor>>,
    /// Underlying Rust RMSProp optimizer state.
    pub inner: coeus_optim::RMSProp<f64, coeus_core::MoiraiBackend>,
}

#[pymethods]
impl PyRMSProp {
    #[new]
    #[pyo3(signature = (params, lr = 1e-2, alpha = 0.99, eps = 1e-8))]
    /// Create an RMSProp optimizer over `params`.
    pub fn new(
        py: Python<'_>,
        params: Vec<NamedPyParameter>,
        lr: f64,
        alpha: f64,
        eps: f64,
    ) -> PyResult<Self> {
        let (params, named) = split_parameters(py, params);
        Ok(Self {
            params,
            inner: coeus_optim::RMSProp::new(named, lr, alpha, eps).map_err(map_backend_error)?,
        })
    }

    /// Perform a single optimization step.
    pub fn step(&mut self, py: Python<'_>) -> PyResult<()> {
        use coeus_optim::traits::Optimizer;
        let result = py.allow_threads(|| self.inner.step());
        sync_parameters(py, &self.params, &self.inner.params);
        result.map_err(map_backend_error)
    }

    /// Zero all parameter gradients.
    pub fn zero_grad(&mut self) -> PyResult<()> {
        use coeus_optim::traits::Optimizer;
        self.inner.zero_grad().map_err(map_backend_error)
    }

    /// Clip gradient norms across all parameters to `max_norm`.
    pub fn clip_grad_norm(&mut self, max_norm: f64) -> PyResult<f64> {
        use coeus_optim::traits::Optimizer;
        self.inner
            .clip_grad_norm(max_norm)
            .map_err(map_backend_error)
    }
}

/// Python-exposed AdaGrad optimizer.
#[pyclass(name = "AdaGrad")]
pub struct PyAdaGrad {
    /// Python-owned parameter tensors being optimized.
    pub params: Vec<Py<PyTensor>>,
    /// Underlying Rust AdaGrad optimizer state.
    pub inner: coeus_optim::AdaGrad<f64, coeus_core::MoiraiBackend>,
}

#[pymethods]
impl PyAdaGrad {
    #[new]
    #[pyo3(signature = (params, lr = 1e-2, eps = 1e-10))]
    /// Create an AdaGrad optimizer over `params`.
    pub fn new(py: Python<'_>, params: Vec<NamedPyParameter>, lr: f64, eps: f64) -> PyResult<Self> {
        let (params, named) = split_parameters(py, params);
        Ok(Self {
            params,
            inner: coeus_optim::AdaGrad::new(named, lr, eps).map_err(map_backend_error)?,
        })
    }

    /// Perform a single optimization step.
    pub fn step(&mut self, py: Python<'_>) -> PyResult<()> {
        use coeus_optim::traits::Optimizer;
        let result = py.allow_threads(|| self.inner.step());
        sync_parameters(py, &self.params, &self.inner.params);
        result.map_err(map_backend_error)
    }

    /// Zero all parameter gradients.
    pub fn zero_grad(&mut self) -> PyResult<()> {
        use coeus_optim::traits::Optimizer;
        self.inner.zero_grad().map_err(map_backend_error)
    }

    /// Clip gradient norms across all parameters to `max_norm`.
    pub fn clip_grad_norm(&mut self, max_norm: f64) -> PyResult<f64> {
        use coeus_optim::traits::Optimizer;
        self.inner
            .clip_grad_norm(max_norm)
            .map_err(map_backend_error)
    }
}

/// Python-exposed AdamW optimizer.
#[pyclass(name = "AdamW")]
pub struct PyAdamW {
    /// Python-owned parameter tensors being optimized.
    pub params: Vec<Py<PyTensor>>,
    /// Underlying Rust AdamW optimizer state.
    pub inner: coeus_optim::AdamW<f64, coeus_core::MoiraiBackend>,
}

#[pymethods]
impl PyAdamW {
    #[new]
    #[pyo3(signature = (params, lr = 1e-3, beta1 = 0.9, beta2 = 0.999, eps = 1e-8, weight_decay = 1e-2))]
    /// Create an AdamW optimizer over `params`.
    pub fn new(
        py: Python<'_>,
        params: Vec<NamedPyParameter>,
        lr: f64,
        beta1: f64,
        beta2: f64,
        eps: f64,
        weight_decay: f64,
    ) -> PyResult<Self> {
        let (params, named) = split_parameters(py, params);
        Ok(Self {
            params,
            inner: coeus_optim::AdamW::new(named, lr, beta1, beta2, eps, weight_decay)
                .map_err(map_backend_error)?,
        })
    }

    /// Perform a single optimization step.
    pub fn step(&mut self, py: Python<'_>) -> PyResult<()> {
        use coeus_optim::traits::Optimizer;
        let result = py.allow_threads(|| self.inner.step());
        sync_parameters(py, &self.params, &self.inner.params);
        result.map_err(map_backend_error)
    }

    /// Zero all parameter gradients.
    pub fn zero_grad(&mut self) -> PyResult<()> {
        use coeus_optim::traits::Optimizer;
        self.inner.zero_grad().map_err(map_backend_error)
    }

    /// Clip gradient norms across all parameters to `max_norm`.
    pub fn clip_grad_norm(&mut self, max_norm: f64) -> PyResult<f64> {
        use coeus_optim::traits::Optimizer;
        self.inner
            .clip_grad_norm(max_norm)
            .map_err(map_backend_error)
    }
}

/// Helper enum for Python-exposed scheduler strategies.
pub enum PySchedulerStrategy {
    /// Step decay: multiply LR by `gamma` every `step_size` epochs.
    StepDecay(coeus_optim::StepDecay),
    /// Cosine annealing: LR follows a cosine curve down to `eta_min`.
    CosineAnneal(coeus_optim::CosineAnneal),
    /// Linear warmup: LR increases linearly from 0 to `base_lr` over `warmup_steps`.
    LinearWarmup(coeus_optim::LinearWarmup),
    /// Warmup then cosine decay: linear warmup followed by cosine annealing.
    WarmupCosine(coeus_optim::WarmupCosine),
}

/// Python-exposed compile-time learning rate scheduler wrapper.
#[pyclass(name = "LrScheduler")]
pub struct PyLrScheduler {
    /// Active scheduling strategy.
    pub strategy: PySchedulerStrategy,
    /// The wrapped optimizer whose LR will be updated each step.
    pub optimizer: PyObject,
    /// Initial (peak) learning rate.
    pub base_lr: f64,
    /// Current training step count.
    pub step: usize,
}

impl PyLrScheduler {
    fn new(
        py: Python<'_>,
        optimizer: PyObject,
        strategy: PySchedulerStrategy,
        base_lr: f64,
    ) -> PyResult<Self> {
        let scheduler = Self {
            strategy,
            optimizer,
            base_lr,
            step: 0,
        };
        scheduler.set_optimizer_lr(py, scheduler.current_lr())?;
        Ok(scheduler)
    }

    fn lr_at(&self, step: usize) -> f64 {
        use coeus_optim::SchedulerStrategy;
        match &self.strategy {
            PySchedulerStrategy::StepDecay(s) => s.lr(self.base_lr, step),
            PySchedulerStrategy::CosineAnneal(s) => s.lr(self.base_lr, step),
            PySchedulerStrategy::LinearWarmup(s) => s.lr(self.base_lr, step),
            PySchedulerStrategy::WarmupCosine(s) => s.lr(self.base_lr, step),
        }
    }

    fn set_optimizer_lr(&self, py: Python<'_>, lr: f64) -> PyResult<()> {
        use coeus_optim::Optimizer;
        let optimizer = self.optimizer.bind(py);
        if let Ok(opt) = optimizer.downcast::<PySGD>() {
            opt.try_borrow_mut()?.inner.set_lr(lr);
        } else if let Ok(opt) = optimizer.downcast::<PyAdam>() {
            opt.try_borrow_mut()?.inner.set_lr(lr);
        } else if let Ok(opt) = optimizer.downcast::<PyAdamW>() {
            opt.try_borrow_mut()?.inner.set_lr(lr);
        } else if let Ok(opt) = optimizer.downcast::<PyRMSProp>() {
            opt.try_borrow_mut()?.inner.set_lr(lr);
        } else if let Ok(opt) = optimizer.downcast::<PyAdaGrad>() {
            opt.try_borrow_mut()?.inner.set_lr(lr);
        } else {
            return Err(pyo3::exceptions::PyTypeError::new_err(
                "Unsupported optimizer type",
            ));
        }
        Ok(())
    }
}

fn positive_period(value: i128, name: &str) -> PyResult<usize> {
    usize::try_from(value)
        .ok()
        .filter(|&n| n > 0)
        .ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err(format!(
                "{name} must be a positive step count that fits in usize"
            ))
        })
}

#[pymethods]
impl PyLrScheduler {
    #[staticmethod]
    /// Multiply the learning rate by `gamma` every `step_size` steps.
    pub fn step_decay(
        py: Python<'_>,
        optimizer: PyObject,
        base_lr: f64,
        step_size: i128,
        gamma: f64,
    ) -> PyResult<Self> {
        let step_size = positive_period(step_size, "step_size")?;
        Self::new(
            py,
            optimizer,
            PySchedulerStrategy::StepDecay(coeus_optim::StepDecay { step_size, gamma }),
            base_lr,
        )
    }

    #[staticmethod]
    /// Anneal the learning rate to `eta_min` over `t_max` steps.
    pub fn cosine_anneal(
        py: Python<'_>,
        optimizer: PyObject,
        base_lr: f64,
        t_max: i128,
        eta_min: f64,
    ) -> PyResult<Self> {
        let t_max = positive_period(t_max, "t_max")?;
        Self::new(
            py,
            optimizer,
            PySchedulerStrategy::CosineAnneal(coeus_optim::CosineAnneal { t_max, eta_min }),
            base_lr,
        )
    }

    #[staticmethod]
    /// Ramp the learning rate linearly from zero over `warmup_steps` steps.
    pub fn linear_warmup(
        py: Python<'_>,
        optimizer: PyObject,
        base_lr: f64,
        warmup_steps: usize,
    ) -> PyResult<Self> {
        Self::new(
            py,
            optimizer,
            PySchedulerStrategy::LinearWarmup(coeus_optim::LinearWarmup { warmup_steps }),
            base_lr,
        )
    }

    #[staticmethod]
    /// Apply linear warmup followed by cosine annealing.
    pub fn warmup_cosine(
        py: Python<'_>,
        optimizer: PyObject,
        base_lr: f64,
        warmup_steps: usize,
        t_max: i128,
        eta_min: f64,
    ) -> PyResult<Self> {
        let t_max = positive_period(t_max, "t_max")?;
        Self::new(
            py,
            optimizer,
            PySchedulerStrategy::WarmupCosine(coeus_optim::WarmupCosine {
                warmup_steps,
                t_max,
                eta_min,
            }),
            base_lr,
        )
    }

    /// After an optimizer update, advance the schedule and set the next learning rate.
    pub fn step(&mut self, py: Python<'_>) -> PyResult<()> {
        let next = self.step + 1;
        self.set_optimizer_lr(py, self.lr_at(next))?;
        self.step = next;
        Ok(())
    }

    /// Apply one optimizer update at the current rate, then advance the schedule.
    pub fn step_optimizer(&mut self, py: Python<'_>) -> PyResult<()> {
        self.optimizer.call_method0(py, "step")?;
        self.step(py)
    }

    /// Return the scheduled rate for the next optimizer update.
    pub fn current_lr(&self) -> f64 {
        self.lr_at(self.step)
    }
}
