use crate::grad_buffer::GradBuffer;
use crate::node::BackwardNode;
use crate::var::Var;
use coeus_core::{Float, Scalar};
use coeus_tensor::Tensor;
use std::sync::Arc;
use tyche_core::{Counter, Seed, SplitMix64, UserDomain};

const DROPOUT_DOMAIN_TAG: u64 = u64::from_le_bytes(*b"cudrop01");
type DropoutStream = Counter<UserDomain<DROPOUT_DOMAIN_TAG>, SplitMix64>;

/// Deterministic counter-addressed pseudo-random number generator backed by
/// Tyche's domain-separated [`SplitMix64`] stream.
pub struct Xorshift64 {
    seed: Seed,
    draw: u64,
}

impl Xorshift64 {
    /// Create a new generator with a seed.
    #[inline]
    pub fn new(seed: u64) -> Self {
        Self {
            seed: Seed::new(seed),
            draw: 0,
        }
    }

    /// Draw the next raw 64-bit generator word.
    #[inline]
    pub fn next_word(&mut self) -> u64 {
        let draw = self.draw;
        self.draw = draw.wrapping_add(1);
        DropoutStream::word(self.seed, 0, draw)
    }

    /// Draw a value uniformly from the half-open unit interval `[0.0, 1.0)`.
    #[inline]
    pub fn next_unit(&mut self) -> f64 {
        let draw = self.draw;
        self.draw = draw.wrapping_add(1);
        DropoutStream::unit::<f64>(self.seed, 0, draw)
    }
}

/// Autograd node for dropout, storing the random mask for backward.
pub struct DropoutNode<T: Scalar, B: coeus_ops::BackendOps<T> + Default> {
    /// Accumulated gradient buffer for the output of this node.
    pub output_grad: Arc<GradBuffer<T, B>>,
    /// Input variables tracked for backward propagation.
    pub inputs: Vec<Var<T, B>>,
    /// Binary dropout mask (1 for kept, 0 for dropped elements).
    pub mask: Tensor<T, B>,
}

impl<T: Float, B: coeus_ops::BackendOps<T> + Default> BackwardNode<T, B> for DropoutNode<T, B> {
    #[inline]
    fn op_name(&self) -> &'static str {
        "dropout"
    }

    #[inline]
    fn output_grad(&self) -> &Arc<GradBuffer<T, B>> {
        &self.output_grad
    }

    #[inline]
    fn inputs(&self) -> &[Var<T, B>] {
        &self.inputs
    }

    #[inline]
    fn backward(
        &self,
        grad_out: &Tensor<T, B>,
        input_grads: &[Option<Arc<GradBuffer<T, B>>>],
    ) -> Result<(), B::Error> {
        let backend = B::default();
        if let Some(Some(ref g)) = input_grads.first() {
            let prod = coeus_ops::mul(grad_out, &self.mask, &backend)?;
            let gl = g.write();
            coeus_ops::add_assign(gl, &prod, &backend)?;
        }

        Ok(())
    }
}

/// Tracked Dropout.
pub fn dropout<T: Float + coeus_core::FloatElement, B: coeus_ops::BackendOps<T> + Default>(
    input: &Var<T, B>,
    p: f64,
    is_training: bool,
    seed: u64,
) -> Result<Var<T, B>, B::Error> {
    if !is_training || p == 0.0 {
        return Ok(input.clone());
    }

    let scale = 1.0 / (1.0 - p);
    let seed = Seed::new(seed);
    let shape = input.tensor.shape_cloned();

    let target_backend = B::default();
    let mask_values: Vec<T> = (0..input.tensor.numel())
        .zip(0_u64..)
        .map(|(_, draw)| {
            let r = DropoutStream::unit::<f64>(seed, 0, draw);
            if r < p {
                T::ZERO
            } else {
                <T as coeus_core::FloatElement>::from_f64(scale)
            }
        })
        .collect();
    let mask = Tensor::<T, B>::from_slice_on(shape.clone(), &mask_values, &target_backend)?;
    let out_tensor = coeus_ops::mul(&input.tensor, &mask, &target_backend)?;

    let requires_grad = crate::grad_mode::should_track_var(input);
    let grad = if requires_grad {
        Some(Arc::new(GradBuffer::new(Tensor::zeros_on(
            shape.clone(),
            &target_backend,
        )?)))
    } else {
        None
    };

    let creator = if requires_grad {
        let output_grad = grad.as_ref().expect("invariant: requires_grad gates both the Some(grad) construction above and this read").clone();
        let inputs = vec![input.clone()];
        let node = DropoutNode {
            output_grad,
            inputs,
            mask,
        };
        Some(Arc::new(node) as Arc<dyn BackwardNode<T, B>>)
    } else {
        None
    };

    Ok(Var {
        tensor: out_tensor,
        grad,
        creator,
    })
}
