// ── Differentiable variable ──

use crate::autodiff_cache::ComputeGraphCache;
use crate::grad_buffer::GradBuffer;
use crate::node::BackwardNode;
use coeus_core::{ComputeBackend, MoiraiBackend, Scalar, Shape};
use coeus_tensor::Tensor;
use std::cell::RefCell;
use std::sync::Arc;

thread_local! {
    static BACKWARD_CACHE: RefCell<ComputeGraphCache> = RefCell::new(ComputeGraphCache::new());
}

/// Get the thread-local backward pass cache for autodiff compilation.
pub fn get_backward_cache() -> ComputeGraphCache {
    BACKWARD_CACHE.with(|cache| cache.borrow().clone())
}

/// Reset the thread-local backward pass cache statistics.
pub fn reset_backward_cache_stats() {
    BACKWARD_CACHE.with(|cache| cache.borrow().reset_stats());
}

/// A differentiable variable wrapping a tensor and its gradient accumulator.
///
/// Tracked operations retain COW snapshots. A write through a leaf, constant,
/// intermediate or view after save invalidates the graph, even for an input
/// whose derivative uses only its shape. Backward checks the live graph before
/// seeding gradients. Finish backward before optimizer updates or other writes.
/// Assigning a different tensor to a field is rebinding, not a storage write.
///
/// # Examples
///
/// Build a small computation graph, run reverse-mode autodiff, and read back the
/// leaf gradients. For `y = x^2` with `x = [3, 4]`, the analytic gradient is
/// `dy/dx = 2x = [6, 8]`.
///
/// ```
/// use coeus_autograd::Var;
/// use coeus_core::MoiraiBackend;
/// use coeus_tensor::Tensor;
///
/// let x = Var::<f32, MoiraiBackend>::new(
///     Tensor::from_slice([2], &[3.0, 4.0]).expect("invariant: example shape matches data"),
///     true,
/// ).expect("invariant: example gradient buffer allocation succeeds");
/// let y = coeus_autograd::mul(&x, &x)
///     .expect("invariant: equal-shaped example operands multiply"); // y = x * x
/// y.backward().expect("invariant: valid autograd fixture completes backward");
/// let grad = x.grad().expect("invariant: backward populates the tracked leaf gradient");
/// assert!((grad.as_slice()[0] - 6.0).abs() < 1e-5); // 2 * 3
/// assert!((grad.as_slice()[1] - 8.0).abs() < 1e-5); // 2 * 4
/// ```
#[derive(Clone)]
pub struct Var<T: Scalar, B: ComputeBackend + Default = MoiraiBackend> {
    /// The tensor value.
    pub tensor: Tensor<T, B>,
    /// Accumulated gradient (None if not tracking).
    pub grad: Option<Arc<GradBuffer<T, B>>>,
    /// The operation that created this variable (None for leaf nodes).
    pub creator: Option<Arc<dyn BackwardNode<T, B>>>,
}

impl<T: Scalar, B: ComputeBackend + Default> Var<T, B> {
    /// Allocate a zeroed gradient buffer for a leaf variable shape.
    #[inline(always)]
    pub(crate) fn grad_buffer(
        shape: Shape,
        backend: &B,
    ) -> Result<Arc<GradBuffer<T, B>>, B::Error> {
        Ok(Arc::new(GradBuffer::new(Tensor::zeros_on(shape, backend)?)))
    }

    /// Allocate an unallocated lazy gradient buffer for a non-leaf intermediate.
    #[inline(always)]
    pub(crate) fn lazy_grad_buffer(shape: Shape) -> Arc<GradBuffer<T, B>> {
        Arc::new(GradBuffer::lazy(shape))
    }

    /// Build an operation result, attaching gradient state and creator only
    /// when tracking is enabled. Non-leaf intermediates defer GPU gradient
    /// storage allocation until the backward pass pushes their first gradient.
    #[inline(always)]
    pub(crate) fn from_tracked_op<N, F>(
        tensor: Tensor<T, B>,
        requires_grad: bool,
        _backend: &B,
        build_node: F,
    ) -> Result<Self, B::Error>
    where
        N: BackwardNode<T, B> + 'static,
        F: FnOnce(Arc<GradBuffer<T, B>>) -> N,
    {
        if !requires_grad {
            return Ok(Self {
                tensor,
                grad: None,
                creator: None,
            });
        }

        let output_grad = Self::lazy_grad_buffer(tensor.shape_cloned());
        let creator = Arc::new(build_node(Arc::clone(&output_grad))) as Arc<dyn BackwardNode<T, B>>;
        Ok(Self {
            tensor,
            grad: Some(output_grad),
            creator: Some(creator),
        })
    }

    /// Create a new leaf variable.
    ///
    /// When `requires_grad` is `true` the leaf allocates a gradient buffer that
    /// accumulates gradients during [`Var::backward`]. A leaf constructed with
    /// `requires_grad = false` is a constant: it carries no gradient state.
    ///
    /// # Examples
    ///
    /// A leaf with `requires_grad = true` accumulates gradients; one with
    /// `requires_grad = false` reports `None`.
    ///
    /// ```
    /// use coeus_autograd::Var;
    /// use coeus_core::MoiraiBackend;
    /// use coeus_tensor::Tensor;
    ///
    /// let x = Var::<f32, MoiraiBackend>::new(
    ///     Tensor::from_slice([2], &[1.0, 2.0]).expect("invariant: example shape matches data"),
    ///     true,
    /// ).expect("invariant: example gradient buffer allocation succeeds");
    /// let c = Var::<f32, MoiraiBackend>::new(
    ///     Tensor::from_slice([2], &[10.0, 20.0]).expect("invariant: example shape matches data"),
    ///     false,
    /// ).expect("invariant: constant example variable needs no gradient buffer");
    /// let y = coeus_autograd::add(&x, &c).expect("invariant: equal-shaped example operands add");
    /// y.backward().expect("invariant: valid autograd fixture completes backward");
    /// assert!(x.grad().is_some()); // tracked leaf: gradient present
    /// assert!(c.grad().is_none()); // constant leaf: no gradient state
    /// ```
    #[inline]
    pub fn new(tensor: Tensor<T, B>, requires_grad: bool) -> Result<Self, B::Error> {
        let grad = if requires_grad {
            Some(Self::grad_buffer(tensor.shape_cloned(), &B::default())?)
        } else {
            None
        };
        Ok(Self {
            tensor,
            grad,
            creator: None,
        })
    }

    /// Create an intermediate variable (result of an op).
    #[inline]
    pub fn with_creator(
        tensor: Tensor<T, B>,
        grad: Option<Arc<GradBuffer<T, B>>>,
        creator: Arc<dyn BackwardNode<T, B>>,
    ) -> Self {
        Self {
            tensor,
            grad,
            creator: Some(creator),
        }
    }

    /// Read the accumulated gradient.
    ///
    /// Returns `None` for constants (leaves built with `requires_grad = false`)
    /// and for intermediate variables produced under a no-grad scope. After
    /// [`Var::backward`], a tracked leaf holds the sum of gradients pushed to it.
    ///
    /// # Examples
    ///
    /// For `y = x + 1` summed to a scalar, `dy/dx = 1` for every element.
    ///
    /// ```
    /// use coeus_autograd::Var;
    /// use coeus_core::MoiraiBackend;
    /// use coeus_tensor::Tensor;
    ///
    /// let x = Var::<f32, MoiraiBackend>::new(
    ///     Tensor::from_slice([3], &[1.0, 2.0, 3.0]).expect("invariant: example shape matches data"),
    ///     true,
    /// ).expect("invariant: example gradient buffer allocation succeeds");
    /// let one = Var::<f32, MoiraiBackend>::new(
    ///     Tensor::from_slice([3], &[1.0; 3]).expect("invariant: example shape matches data"),
    ///     false,
    /// ).expect("invariant: constant example variable needs no gradient buffer");
    /// let y = coeus_autograd::add(&x, &one).expect("invariant: equal-shaped example operands add");
    /// let loss = coeus_autograd::sum(&y).expect("invariant: example reduction succeeds");
    /// loss.backward().expect("invariant: valid autograd fixture completes backward");
    /// let grad = x.grad().expect("invariant: backward populates the tracked leaf gradient");
    /// assert!((grad.as_slice()[0] - 1.0).abs() < 1e-5);
    /// assert!((grad.as_slice()[1] - 1.0).abs() < 1e-5);
    /// assert!((grad.as_slice()[2] - 1.0).abs() < 1e-5);
    /// ```
    #[inline]
    pub fn grad(&self) -> Option<Tensor<T, B>> {
        self.grad.as_ref().and_then(|g| g.try_clone_tensor())
    }

    /// Set the gradient tensor.
    #[inline]
    pub fn set_grad(&self, grad: Tensor<T, B>) {
        if let Some(ref g) = self.grad {
            g.set(grad);
        }
    }

    /// Zero the accumulated gradient.
    ///
    /// Useful when a leaf is reused across multiple backward passes: call
    /// `zero_grad` between passes so gradients accumulate from a clean slate
    /// rather than summing across passes.
    ///
    /// # Examples
    ///
    /// Running backward twice without `zero_grad` accumulates; calling
    /// `zero_grad` between passes resets the buffer to zero.
    ///
    /// ```
    /// use coeus_autograd::Var;
    /// use coeus_core::MoiraiBackend;
    /// use coeus_tensor::Tensor;
    ///
    /// let x = Var::<f32, MoiraiBackend>::new(
    ///     Tensor::from_slice([2], &[2.0, 3.0]).expect("invariant: example shape matches data"),
    ///     true,
    /// ).expect("invariant: example gradient buffer allocation succeeds");
    /// let y = coeus_autograd::sum(&x).expect("invariant: example reduction succeeds");
    ///
    /// y.backward().expect("invariant: valid autograd fixture completes backward");
    /// let g1 = x.grad().expect("invariant: backward populates the tracked leaf gradient");
    /// assert!((g1.as_slice()[0] - 1.0).abs() < 1e-5);
    ///
    /// // Second backward would accumulate; zero first.
    /// x.zero_grad().expect("invariant: example gradient buffer is writable");
    /// assert!((x.grad().expect("invariant: tracked leaf retains its gradient buffer").as_slice()[0]
    ///     - 0.0).abs() < 1e-5);
    /// ```
    #[inline]
    pub fn zero_grad(&self) -> Result<(), B::Error> {
        use coeus_core::Storage;
        if let Some(ref g) = self.grad {
            if let Some(tensor) = g.try_write() {
                let backend = B::default();
                if tensor.is_contiguous()
                    && tensor.layout().offset() == 0
                    && tensor.storage().len() == tensor.numel()
                {
                    backend.fill_zero(tensor.storage_mut()?)?;
                } else {
                    *tensor = Tensor::zeros_on(tensor.shape_cloned(), &backend)?;
                }
            }
        }
        Ok(())
    }

    /// Run reverse-mode autodiff from this variable, seeding with `Tensor::ones`.
    ///
    /// Equivalent to `self.backward_with_seed(Tensor::ones(self.tensor.shape().to_vec()))`.
    ///
    /// # Examples
    ///
    /// For `y = x^2` summed to a scalar, `backward` seeds the scalar output with
    /// 1 and propagates `dy/dx = 2x` to the leaf.
    ///
    /// ```
    /// use coeus_autograd::Var;
    /// use coeus_core::MoiraiBackend;
    /// use coeus_tensor::Tensor;
    ///
    /// let x = Var::<f32, MoiraiBackend>::new(
    ///     Tensor::from_slice([2], &[3.0, 4.0]).expect("invariant: example shape matches data"),
    ///     true,
    /// ).expect("invariant: example gradient buffer allocation succeeds");
    /// let y = coeus_autograd::mul(&x, &x)
    ///     .expect("invariant: equal-shaped example operands multiply");
    /// let loss = coeus_autograd::sum(&y).expect("invariant: example reduction succeeds");
    /// loss.backward().expect("invariant: valid autograd fixture completes backward");
    /// let grad = x.grad().expect("invariant: backward populates the tracked leaf gradient");
    /// assert!((grad.as_slice()[0] - 6.0).abs() < 1e-5); // 2 * 3
    /// assert!((grad.as_slice()[1] - 8.0).abs() < 1e-5); // 2 * 4
    /// ```
    #[inline]
    ///
    /// # Errors
    ///
    /// Returns the backend error when gradient computation or accumulation
    /// cannot complete.
    pub fn backward(&self) -> Result<(), B::Error> {
        let seed = Tensor::ones_on(self.tensor.shape(), &B::default())?;
        self.backward_with_seed(seed)
    }

    /// Run reverse-mode autodiff from this variable, seeding with the given gradient.
    ///
    /// Sets `self.grad = seed` and propagates backwards through the computation graph.
    /// This enables testing with non-uniform upstream gradients (e.g. for softmax,
    /// where a uniform seed produces zero input gradient due to Jacobian row-sums).
    ///
    /// # Errors
    ///
    /// Returns the backend error when gradient computation or accumulation
    /// cannot complete.
    ///
    /// # Panics
    /// If `seed.shape()` does not match `self.tensor.shape()`.
    #[inline]
    pub fn backward_with_seed(&self, seed: Tensor<T, B>) -> Result<(), B::Error> {
        assert_eq!(
            seed.shape(),
            self.tensor.shape(),
            "backward_with_seed: seed shape {:?} must match tensor shape {:?}",
            seed.shape(),
            self.tensor.shape()
        );

        // Topological sort with graph metadata caching. The helper always
        // returns live node Arcs for this graph; cached metadata is used only
        // for repeated-pattern accounting and hit/miss tracking.
        let cache = get_backward_cache();
        let order =
            crate::backward_cache::topological_sort_with_cache(self.creator.as_ref(), &cache);

        // Validate the entire live DAG before touching any gradient, including
        // on topology cache hits. This prevents partial accumulation on sibling
        // branches and never materializes lazy gradients or device values.
        for node in &order {
            for input in node.inputs() {
                input.tensor.validate_snapshot(node.op_name())?;
            }
            node.validate_saved_tensors()?;
        }

        // Seed with the provided gradient
        let root_grad_ptr = self.grad.as_ref().map(Arc::as_ptr);
        if let Some(ref g) = self.grad {
            g.set(seed);
        }

        let backend = B::default();
        // Propagate in reverse topological order
        for node in order.into_iter().rev() {
            let out_grad_buf = node.output_grad();
            let Some(out_grad) = out_grad_buf.try_read() else {
                continue;
            };
            let input_grads: Vec<Option<Arc<GradBuffer<T, B>>>> =
                node.inputs().iter().map(|v| v.grad.clone()).collect();
            if !node.uses_lazy_input_grads() {
                for ig in input_grads.iter().flatten() {
                    ig.ensure_allocated(&backend)?;
                }
            }
            node.backward(out_grad, &input_grads)?;
            // Eagerly release non-leaf intermediate output gradients after their
            // owning node completes so pooled device buffers can be reused by
            // upstream nodes during the same backward pass.
            if root_grad_ptr != Some(Arc::as_ptr(out_grad_buf)) {
                out_grad_buf.release();
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::Var;
    use crate::{BackwardNode, GradBuffer};
    use coeus_core::{BackendError, MoiraiBackend};
    use coeus_tensor::Tensor;
    use std::sync::Arc;

    struct FailingNode {
        output_grad: Arc<GradBuffer<f32, MoiraiBackend>>,
        inputs: Vec<Var<f32, MoiraiBackend>>,
    }

    impl BackwardNode<f32, MoiraiBackend> for FailingNode {
        fn op_name(&self) -> &'static str {
            "failing_test_node"
        }

        fn output_grad(&self) -> &Arc<GradBuffer<f32, MoiraiBackend>> {
            &self.output_grad
        }

        fn inputs(&self) -> &[Var<f32, MoiraiBackend>] {
            &self.inputs
        }

        fn backward(
            &self,
            _grad_out: &Tensor<f32, MoiraiBackend>,
            _input_grads: &[Option<Arc<GradBuffer<f32, MoiraiBackend>>>],
        ) -> Result<(), BackendError> {
            Err(BackendError::Storage {
                operation: "failing_test_node",
                reason: "injected gradient accumulation failure".to_owned(),
            })
        }
    }

    #[test]
    fn backward_returns_the_exact_node_error() {
        let tensor =
            Tensor::from_slice([1], &[1.0]).expect("invariant: test backend operation succeeds");
        let output_grad = Arc::new(GradBuffer::new(
            Tensor::zeros([1]).expect("invariant: test backend operation succeeds"),
        ));
        let node = Arc::new(FailingNode {
            output_grad: Arc::clone(&output_grad),
            inputs: Vec::new(),
        });
        let output = Var::with_creator(tensor, Some(output_grad), node);

        assert_eq!(
            output.backward(),
            Err(BackendError::Storage {
                operation: "failing_test_node",
                reason: "injected gradient accumulation failure".to_owned(),
            })
        );
    }

    #[test]
    fn lazy_intermediate_grad_buffers_defer_alloc_and_release_after_backward() {
        let x = Var::<f32, MoiraiBackend>::new(
            Tensor::from_slice([2, 2], &[1.0, 2.0, 3.0, 4.0])
                .expect("invariant: test tensor creation succeeds"),
            true,
        )
        .expect("invariant: leaf creation succeeds");
        let w = Var::<f32, MoiraiBackend>::new(
            Tensor::from_slice([2, 2], &[2.0, -1.0, 0.5, 3.0])
                .expect("invariant: test tensor creation succeeds"),
            true,
        )
        .expect("invariant: leaf creation succeeds");

        // Diamond/fan-out graph exercising add, mul, reshape, and permute.
        let p = crate::mul(&x, &w).expect("invariant: mul succeeds");
        let s = crate::add(&p, &x).expect("invariant: add succeeds");
        let r = crate::reshape(&s, [4]).expect("invariant: reshape succeeds");
        let t = crate::permute(&p, &[1, 0]).expect("invariant: permute succeeds");
        let t_flat = crate::reshape(&t, [4]).expect("invariant: reshape succeeds");
        let combined = crate::add(&r, &t_flat).expect("invariant: add succeeds");
        let loss = crate::sum(&combined).expect("invariant: sum succeeds");

        // Non-leaf intermediates must NOT allocate GradBuffers during forward.
        assert!(p.grad.as_ref().expect("tracked").is_lazy());
        assert!(s.grad.as_ref().expect("tracked").is_lazy());
        assert!(r.grad.as_ref().expect("tracked").is_lazy());
        assert!(t.grad.as_ref().expect("tracked").is_lazy());
        assert!(combined.grad.as_ref().expect("tracked").is_lazy());
        // Leaf variables keep their allocated gradient buffers.
        assert!(x.grad.as_ref().expect("tracked").is_allocated());
        assert!(w.grad.as_ref().expect("tracked").is_allocated());

        loss.backward().expect("invariant: backward succeeds");

        // Non-root intermediates are released immediately after backward.
        assert!(!p.grad.as_ref().expect("tracked").is_allocated());
        assert!(!s.grad.as_ref().expect("tracked").is_allocated());
        assert!(!r.grad.as_ref().expect("tracked").is_allocated());
        assert!(!t.grad.as_ref().expect("tracked").is_allocated());
        assert!(!combined.grad.as_ref().expect("tracked").is_allocated());

        // Analytically:
        //   loss = sum(x * w + x + (x * w)^T) = sum(2 * x * w + x)
        //   dL/dx = 2 * w + 1 = [5, -1, 2, 7]
        //   dL/dw = 2 * x     = [2,  4, 6, 8]
        let gx = x.grad().expect("leaf grad must remain intact");
        let gw = w.grad().expect("leaf grad must remain intact");
        let expected_x = [5.0_f32, -1.0, 2.0, 7.0];
        let expected_w = [2.0_f32, 4.0, 6.0, 8.0];
        for (&got, &want) in gx.as_slice().iter().zip(expected_x.iter()) {
            assert!((got - want).abs() < 1e-5, "dL/dx: got={got} want={want}");
        }
        for (&got, &want) in gw.as_slice().iter().zip(expected_w.iter()) {
            assert!((got - want).abs() < 1e-5, "dL/dw: got={got} want={want}");
        }

        // zero_grad resets leaf buffers on-device and leaves fresh graph accumulation exact.
        x.zero_grad().expect("invariant: zero_grad succeeds");
        w.zero_grad().expect("invariant: zero_grad succeeds");
        assert!(x
            .grad()
            .expect("leaf grad")
            .as_slice()
            .iter()
            .all(|&v| v == 0.0));
        assert!(w
            .grad()
            .expect("leaf grad")
            .as_slice()
            .iter()
            .all(|&v| v == 0.0));

        // Second pass accumulates twice (simulating grad_accum_steps = 2) on shared Var `add(x, x)`.
        for _ in 0..2 {
            let doubled = crate::add(&x, &x).expect("invariant: add(x, x) succeeds");
            let l2 = crate::sum(&doubled).expect("invariant: sum succeeds");
            l2.backward().expect("invariant: backward succeeds");
        }
        let gx2 = x.grad().expect("leaf grad");
        assert!(gx2.as_slice().iter().all(|&v| (v - 4.0).abs() < 1e-5));
    }

    #[test]
    fn multi_backward_over_shared_released_intermediate_re_materializes_without_panic() {
        let x = Var::<f32, MoiraiBackend>::new(
            Tensor::from_slice([2], &[2.0, 3.0]).expect("invariant: test tensor"),
            true,
        )
        .expect("invariant: leaf");
        let w = Var::<f32, MoiraiBackend>::new(
            Tensor::from_slice([2], &[4.0, 5.0]).expect("invariant: test tensor"),
            true,
        )
        .expect("invariant: leaf");

        // Shared non-leaf intermediate `mid` feeds two separate losses.
        let mid = crate::mul(&x, &w).expect("invariant: mul");
        let l1 = crate::sum(&crate::add(&mid, &x).expect("add")).expect("sum");
        let l2 = crate::sum(&crate::mul(&mid, &w).expect("mul")).expect("sum");

        l1.backward().expect("invariant: first backward succeeds");
        assert!(
            !mid.grad.as_ref().expect("tracked").is_allocated(),
            "non-root intermediate should be released after first backward"
        );
        // Second backward through the same released `mid` must safely re-allocate.
        l2.backward().expect("invariant: second backward succeeds");

        // Analytically:
        //   dL1/dx = w + 1,   dL2/dx = w^2       => total = w^2 + w + 1 = [21, 31]
        //   dL1/dw = x,       dL2/dw = 2 * x * w => total = x + 2*x*w   = [18, 33]
        let gx = x.grad().expect("leaf grad");
        let gw = w.grad().expect("leaf grad");
        assert!((gx.as_slice()[0] - 21.0).abs() < 1e-4);
        assert!((gx.as_slice()[1] - 31.0).abs() < 1e-4);
        assert!((gw.as_slice()[0] - 18.0).abs() < 1e-4);
        assert!((gw.as_slice()[1] - 33.0).abs() < 1e-4);
    }

    #[test]
    fn lazy_grad_buffers_match_uncheckpointed_with_checkpoint_and_diamond() {
        let x1 = Var::<f32, MoiraiBackend>::new(
            Tensor::from_slice([2, 2], &[0.5, -1.0, 1.5, 2.0])
                .expect("invariant: test tensor creation succeeds"),
            true,
        )
        .expect("invariant: leaf creation succeeds");
        let w1 = Var::<f32, MoiraiBackend>::new(
            Tensor::from_slice([2, 2], &[1.2, 0.3, -0.7, 0.9])
                .expect("invariant: test tensor creation succeeds"),
            true,
        )
        .expect("invariant: leaf creation succeeds");

        let x2 = Var::<f32, MoiraiBackend>::new(x1.tensor.clone(), true)
            .expect("invariant: leaf creation succeeds");
        let w2 = Var::<f32, MoiraiBackend>::new(w1.tensor.clone(), true)
            .expect("invariant: leaf creation succeeds");

        let p1 = crate::mul(&x1, &w1).expect("mul");
        let y1 = crate::add(&p1, &x1).expect("add");
        let l1 = crate::sum(&y1).expect("sum");
        l1.backward().expect("backward");

        let w_cap = w2.clone();
        let y2 = crate::checkpoint_with_params(std::slice::from_ref(&x2), true, move |inputs| {
            let p = crate::mul(&inputs[0], &w_cap)?;
            crate::add(&p, &inputs[0])
        })
        .expect("checkpoint");
        let l2 = crate::sum(&y2).expect("sum");
        l2.backward().expect("backward");

        for (&a, &b) in x1
            .grad()
            .expect("x1 grad")
            .as_slice()
            .iter()
            .zip(x2.grad().expect("x2 grad").as_slice().iter())
        {
            assert!((a - b).abs() < 1e-5, "x grad mismatch: {a} vs {b}");
        }
        for (&a, &b) in w1
            .grad()
            .expect("w1 grad")
            .as_slice()
            .iter()
            .zip(w2.grad().expect("w2 grad").as_slice().iter())
        {
            assert!((a - b).abs() < 1e-5, "w grad mismatch: {a} vs {b}");
        }
    }
}
