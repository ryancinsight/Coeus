//! CPU message passing as a single autograd node.
//!
//! Each path contributes `c * x[sender] * y[edge] * w[edge]` to `h[receiver]`.
//! All tensors are contiguous `[rows, segments, lanes]`. Coefficients and
//! topology are constants. The graph owns both compiled descriptors and
//! shares a bounded scratch allocation across calls, including backward.
use crate::{BackwardNode, GradBuffer, Var};
use coeus_core::{BackendError, MoiraiBackend, Scalar};
use coeus_tensor::Tensor;
pub use leto_ops::application::sparse::polynomial::Path;
use leto_ops::application::sparse::polynomial::{
    Element, Error, Layout, Operation, Plan, Rows, Topology,
};
use std::sync::{Arc, Mutex};

/// Compiled forward and all three adjoints for one changing graph.
/// Hold this in an Arc. A live tape retains a strong reference, so topology
/// can only be refreshed once previous tracked results have been dropped.
pub struct Messages<T> {
    forward: Plan<T, 3>,
    reverse: Plan<T, 3>,
    maps: [Topology; 2],
    scratch: Mutex<Vec<T>>,
    segments: [usize; 4],
    width: usize,
    capacity: usize,
}

/// Typed forward failure.
#[derive(Debug, thiserror::Error)]
pub enum MessageError {
    /// Invalid descriptor, binding or topology.
    #[error(transparent)]
    Plan(#[from] Error),
    /// Tensor allocation or storage failure.
    #[error(transparent)]
    Backend(#[from] BackendError),
}

impl<T: Element> Messages<T> {
    /// Segment counts are for x, y, w, h respectively. Rows count sender
    /// and receiver nodes. Capacity is the maximum number of edges.
    pub fn new(
        rows: [usize; 2],
        capacity: usize,
        segments: [usize; 4],
        width: usize,
        paths: Vec<Path<3>>,
    ) -> Result<Self, Error> {
        let x = Layout::dense(Rows::Indexed(0), segments[0], width)?;
        let y = Layout::dense(Rows::Batch, segments[1], width)?;
        let w = Layout::dense(Rows::Batch, segments[2], width)?;
        let h = Layout::dense(Rows::Indexed(1), segments[3], width)?;
        for (n, l) in [(rows[0], x), (capacity, y), (capacity, w), (rows[1], h)] {
            n.checked_mul(l.pitch)
                .and_then(|v| v.checked_mul(std::mem::size_of::<T>()))
                .filter(|&v| v <= isize::MAX as usize)
                .ok_or(Error::Overflow)?;
        }
        // Replace factor j with the upstream gather. Its former segment
        // becomes the target. This also transposes scatter and gather.
        let mut adjoints = Vec::with_capacity(3);
        for j in 0..3 {
            let mut inputs = [0, 1, 2];
            inputs[j] = 3;
            let mut terms = Vec::new();
            terms
                .try_reserve_exact(paths.len())
                .map_err(|_| Error::Allocation)?;
            for mut p in paths.iter().copied() {
                std::mem::swap(&mut p.segments[j], &mut p.target);
                terms.push(p);
            }
            adjoints.push(Operation {
                inputs,
                output: j,
                paths: terms,
            });
        }
        let forward = Plan::new(
            width,
            vec![x, y, w],
            vec![h],
            vec![Operation {
                inputs: [0, 1, 2],
                output: 0,
                paths,
            }],
        )?;
        let reverse = Plan::new(width, vec![x, y, w, h], vec![x, y, w], adjoints)?;
        let scratch = Mutex::new(reverse.scratch(1)?);
        Ok(Self {
            forward,
            reverse,
            maps: [
                Topology::new(rows[0], capacity)?,
                Topology::new(rows[1], capacity)?,
            ],
            scratch,
            segments,
            width,
            capacity,
        })
    }

    /// Replace both maps atomically with respect to validation. No allocations.
    pub fn refresh(&mut self, sender: &[usize], receiver: &[usize]) -> Result<(), Error> {
        if sender.len() != receiver.len() {
            return Err(Error::Shape);
        }
        if sender.len() > self.capacity {
            return Err(Error::Capacity);
        }
        for (map, ids) in self.maps.iter().zip([sender, receiver]) {
            if let Some((i, &id)) = ids.iter().enumerate().find(|(_, id)| **id >= map.rows()) {
                return Err(Error::Index(id, i));
            }
        }
        self.maps[0].refresh(sender)?;
        self.maps[1].refresh(receiver)
    }
    fn batch(&self) -> usize {
        self.maps[0].indices().len()
    }
    fn shape(&self, i: usize) -> [usize; 3] {
        let rows = match i {
            0 => self.maps[0].rows(),
            3 => self.maps[1].rows(),
            _ => self.batch(),
        };
        [rows, self.segments[i], self.width]
    }
}

impl<T: Scalar + Element> Messages<T> {
    /// Evaluate and, when recording, retain just the three inputs and plan.
    pub fn apply(
        self: &Arc<Self>,
        x: &Var<T>,
        y: &Var<T>,
        w: &Var<T>,
    ) -> Result<Var<T>, MessageError> {
        let args = [x, y, w];
        for (j, arg) in args.iter().enumerate() {
            if arg.tensor.shape() != self.shape(j) || !arg.tensor.is_contiguous() {
                return Err(Error::Shape.into());
            }
        }
        let mut out = Tensor::zeros(self.shape(3))?;
        self.forward.execute(
            self.batch(),
            &[&self.maps[0], &self.maps[1]],
            &args.map(|a| a.tensor.as_slice()),
            &mut [Some(out.as_mut_slice()?)],
            &mut self.scratch.lock().map_err(|_| Error::Capacity)?[..],
            1,
        )?;
        let record = args.into_iter().any(crate::grad_mode::should_track_var);
        Ok(Var::from_tracked_op(out, record, &MoiraiBackend, |grad| {
            MessageNode {
                grad,
                inputs: args.map(Clone::clone),
                graph: Arc::clone(self),
            }
        })?)
    }
}

struct MessageNode<T: Scalar> {
    grad: Arc<GradBuffer<T, MoiraiBackend>>,
    inputs: [Var<T>; 3],
    graph: Arc<Messages<T>>,
}

fn failure(e: Error) -> BackendError {
    BackendError::InvalidNumericInput {
        operation: "segmented_polynomial",
        reason: e.to_string(),
    }
}

impl<T: Scalar + Element> BackwardNode<T> for MessageNode<T> {
    fn op_name(&self) -> &'static str {
        "segmented_polynomial"
    }
    fn output_grad(&self) -> &Arc<GradBuffer<T, MoiraiBackend>> {
        &self.grad
    }
    fn inputs(&self) -> &[Var<T>] {
        &self.inputs
    }
    fn backward(
        &self,
        g: &Tensor<T>,
        grads: &[Option<Arc<GradBuffer<T, MoiraiBackend>>>],
    ) -> Result<(), BackendError> {
        let plan = &self.graph;
        if grads.len() != 3 || !g.is_contiguous() || g.shape() != plan.shape(3) {
            return Err(failure(Error::Shape));
        }
        let mut tmp = plan.scratch.lock().map_err(|_| failure(Error::Capacity))?;
        let [x, y, w] = &self.inputs;
        let data = [
            x.tensor.as_slice(),
            y.tensor.as_slice(),
            w.tensor.as_slice(),
            g.as_slice(),
        ];
        let mut run = |outputs: &mut [Option<&mut [T]>]| {
            plan.reverse
                .execute(
                    plan.batch(),
                    &[&plan.maps[0], &plan.maps[1]],
                    &data,
                    outputs,
                    &mut tmp,
                    1,
                )
                .map_err(failure)
        };
        // Never borrow a GradBuffer twice. Reused variables are uncommon,
        // but their adjoints must add to the same leaf in operand order.
        let mut repeated = false;
        for (i, slot) in grads.iter().enumerate() {
            if let Some(dst) = slot {
                if Arc::ptr_eq(dst, &self.grad) {
                    return Err(failure(Error::Shape));
                }
                let t = dst.try_read().ok_or_else(|| failure(Error::Shape))?;
                if !t.is_contiguous() || t.shape() != plan.shape(i) {
                    return Err(failure(Error::Shape));
                }
                repeated |= grads[..i]
                    .iter()
                    .flatten()
                    .any(|prev| Arc::ptr_eq(dst, prev));
            }
        }
        if repeated {
            for (i, slot) in grads.iter().enumerate() {
                if let Some(dst) = slot {
                    let mut outputs = [None, None, None];
                    outputs[i] = Some(dst.write().as_mut_slice()?);
                    run(&mut outputs)?;
                }
            }
            return Ok(());
        }
        let mut outputs = [None, None, None];
        for (out, slot) in outputs.iter_mut().zip(grads) {
            if let Some(dst) = slot {
                *out = Some(dst.write().as_mut_slice()?);
            }
        }
        run(&mut outputs)
    }
}
