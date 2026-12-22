// ── Embedding layer module ──

use crate::module::{Module, ModuleError};
use coeus_autograd::Var;
use coeus_core::{MoiraiBackend, Scalar};
use coeus_tensor::Tensor;

/// Embedding layer mapping discrete token indices to dense vectors.
#[derive(Clone)]
pub struct Embedding<T: Scalar, B: coeus_ops::BackendOps<T> + Default = MoiraiBackend> {
    /// Weight matrix: [num_embeddings, embedding_dim]
    pub weight: Var<T, B>,
    /// Number of embeddings (vocabulary size)
    pub num_embeddings: usize,
    /// Dimension of each embedding vector
    pub embedding_dim: usize,
    /// Optional index whose row is forced to all-zeros and whose gradient is zeroed.
    pub padding_idx: Option<usize>,
}

impl<T: Scalar, B: coeus_ops::BackendOps<T> + Default> Embedding<T, B> {
    /// Create an Embedding layer with weights initialized to ones.
    pub fn new(
        num_embeddings: usize,
        embedding_dim: usize,
    ) -> Result<Self, crate::init::InitializationError<B::Error>> {
        let backend = B::default();
        let w_tensor = Tensor::ones_on([num_embeddings, embedding_dim], &backend)?;
        let weight = Var::new(w_tensor, true)?;
        Ok(Self {
            weight,
            num_embeddings,
            embedding_dim,
            padding_idx: None,
        })
    }

    /// Create with explicit `padding_idx`.
    ///
    /// Row `padding_idx` in the weight matrix is zeroed on construction and
    /// its gradient is zeroed by the autograd embedding backward node.
    pub fn with_padding_idx(
        num_embeddings: usize,
        embedding_dim: usize,
        padding_idx: usize,
    ) -> Result<Self, crate::init::InitializationError<B::Error>>
    where
        B::DeviceBuffer<T>:
            coeus_core::CpuAddressableStorage<T> + coeus_core::CpuAddressableStorageMut<T>,
    {
        assert!(
            padding_idx < num_embeddings,
            "Embedding::with_padding_idx: padding_idx {padding_idx} out of bounds [0, {num_embeddings})"
        );
        let backend = B::default();
        let mut w_data = vec![T::ONE; num_embeddings * embedding_dim];
        let start = padding_idx * embedding_dim;
        for v in &mut w_data[start..start + embedding_dim] {
            *v = T::ZERO;
        }
        let w_tensor =
            Tensor::from_slice_on(vec![num_embeddings, embedding_dim], &w_data, &backend)?;
        let weight = Var::new(w_tensor, true)?;
        Ok(Self {
            weight,
            num_embeddings,
            embedding_dim,
            padding_idx: Some(padding_idx),
        })
    }

    /// Create an Embedding layer with weights initialized from `N(0, std_dev^2)`.
    ///
    /// # Errors
    ///
    /// Returns [`crate::init::InitializationError`] if the dimensions are zero,
    /// `std_dev` is invalid, or the backend random draw fails.
    pub fn new_normal(
        num_embeddings: usize,
        embedding_dim: usize,
        std_dev: f64,
        seed: u64,
    ) -> Result<Self, crate::init::InitializationError<B::Error>>
    where
        T: coeus_core::Float + coeus_cpu::RealScalar,
        B: coeus_ops::RandomInitOps<T>,
    {
        let backend = B::default();
        let w_tensor = Tensor::zeros_on([num_embeddings, embedding_dim], &backend)?;
        let mut weight = Var::new(w_tensor, true)?;
        crate::init::normal_with_seed(&mut weight, 0.0, std_dev, seed)?;
        Ok(Self {
            weight,
            num_embeddings,
            embedding_dim,
            padding_idx: None,
        })
    }

    /// Create an Embedding layer initialized from `N(0, std_dev^2)` with an
    /// explicit zeroed `padding_idx` row.
    ///
    /// # Errors
    ///
    /// Returns [`crate::init::InitializationError`] if `std_dev` is invalid or
    /// the backend initialization fails.
    pub fn new_normal_with_padding_idx(
        num_embeddings: usize,
        embedding_dim: usize,
        std_dev: f64,
        seed: u64,
        padding_idx: usize,
    ) -> Result<Self, crate::init::InitializationError<B::Error>>
    where
        T: coeus_core::Float + coeus_cpu::RealScalar,
        B: coeus_ops::RandomInitOps<T>,
        B::DeviceBuffer<T>:
            coeus_core::CpuAddressableStorage<T> + coeus_core::CpuAddressableStorageMut<T>,
    {
        if padding_idx >= num_embeddings {
            return Err(crate::init::InitializationError::InvalidFan {
                parameter: "padding_idx",
                value: padding_idx,
            });
        }
        let mut emb = Self::new_normal(num_embeddings, embedding_dim, std_dev, seed)?;
        let slice = emb.weight.tensor.as_mut_slice()?;
        let start = padding_idx * embedding_dim;
        for v in &mut slice[start..start + embedding_dim] {
            *v = T::ZERO;
        }
        emb.padding_idx = Some(padding_idx);
        Ok(emb)
    }

    /// Construct an Embedding layer from an existing rank-2 weight variable.
    ///
    /// # Errors
    ///
    /// Returns [`ModuleError::InvalidRank`] if `weight` is not rank-2 or
    /// [`ModuleError::ShapeMismatch`] if `padding_idx` is out of bounds.
    pub fn from_weight(
        weight: Var<T, B>,
        padding_idx: Option<usize>,
    ) -> Result<Self, ModuleError<B::Error>> {
        let shape = weight.tensor.shape();
        if shape.len() != 2 {
            return Err(ModuleError::InvalidRank {
                module: "Embedding",
                expected: "2",
                actual: shape.len(),
            });
        }
        let num_embeddings = shape[0];
        let embedding_dim = shape[1];
        if let Some(pad) = padding_idx {
            if pad >= num_embeddings {
                return Err(ModuleError::ShapeMismatch {
                    module: "Embedding",
                    parameter: "padding_idx must be within [0, num_embeddings)",
                    expected: vec![num_embeddings],
                    actual: vec![pad],
                });
            }
        }
        Ok(Self {
            weight,
            num_embeddings,
            embedding_dim,
            padding_idx,
        })
    }

    /// Forward pass using an explicit integer index tensor.
    ///
    /// # Errors
    ///
    /// Returns [`ModuleError::ShapeMismatch`] when an index is negative or
    /// outside the configured embedding vocabulary.
    pub fn forward_indices<I: Scalar + 'static>(
        &self,
        indices: &Tensor<I, B>,
    ) -> Result<Var<T, B>, ModuleError<B::Error>> {
        validate_indices(indices, self.num_embeddings, "Embedding")?;
        Ok(coeus_autograd::embedding_with_padding_idx(
            &self.weight,
            indices,
            self.padding_idx,
        )?)
    }

    /// Device-resident forward pass for `u32` token indices using
    /// [`coeus_ops::EmbeddingOps`], avoiding host readback for index validation.
    ///
    /// Bounds checking is performed by the backend kernel (or CPU impl).
    ///
    /// # Errors
    ///
    /// Returns [`ModuleError::Backend`] when an index is out of range or
    /// backend dispatch fails.
    pub fn forward_u32_device(
        &self,
        indices: &Tensor<u32, B>,
    ) -> Result<Var<T, B>, ModuleError<B::Error>>
    where
        B: coeus_ops::EmbeddingOps<T>,
        B::Error: From<coeus_core::BackendError>,
    {
        Ok(coeus_autograd::embedding_device(
            &self.weight,
            indices,
            self.padding_idx,
        )?)
    }
}

impl<T: Scalar, B: coeus_ops::BackendOps<T> + Default> Module<T, B> for Embedding<T, B> {
    fn parameters(&self) -> Vec<Var<T, B>> {
        vec![self.weight.clone()]
    }

    fn load_parameters(&mut self, params: &[Var<T, B>]) {
        self.weight = params[0].clone();
    }

    fn forward(&self, input: &Var<T, B>) -> Result<Var<T, B>, ModuleError<B::Error>> {
        validate_indices(&input.tensor, self.num_embeddings, "Embedding")?;
        Ok(coeus_autograd::embedding_with_padding_idx(
            &self.weight,
            &input.tensor,
            self.padding_idx,
        )?)
    }
}

fn validate_indices<I: Scalar, B: coeus_core::ComputeBackend + Default>(
    indices: &Tensor<I, B>,
    num_embeddings: usize,
    module: &'static str,
) -> Result<(), ModuleError<B::Error>> {
    let backend = B::default();
    for (position, &index) in indices.host_cow_on(&backend)?.iter().enumerate() {
        let value = <I as coeus_core::NumericElement>::to_f64(index);
        if !value.is_finite()
            || value < 0.0
            || value.trunc() != value
            || value >= coeus_core::FloatElement::from_count(num_embeddings)
        {
            return Err(ModuleError::ShapeMismatch {
                module,
                parameter: "indices must be finite integers within the embedding vocabulary",
                expected: vec![num_embeddings],
                actual: vec![position],
            });
        }
    }

    Ok(())
}
