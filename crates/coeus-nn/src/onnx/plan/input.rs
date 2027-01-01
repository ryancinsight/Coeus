//! Bind logical tensor views to independently owned graph activations.
use super::{CompiledGraph, HostVal, OnnxWorkspace, SmallShape};
use crate::onnx::{OnnxError, OnnxResult, OnnxValue};
use coeus_core::ComputeBackend;
use std::borrow::Cow;

impl OnnxWorkspace {
    /// Only a materialized input can retire without having checked out
    /// storage. Keep it if it fills a gap in the cache. Ordinary activations
    /// must return even when another compatible buffer is free, as a graph
    /// can need multiple simultaneous buffers of the same size.
    pub(in crate::onnx) fn recycle_slot(&mut self, slot: usize, value: HostVal) {
        if let Some(index) = self.materialized.iter().position(|&id| id == slot) {
            self.materialized.swap_remove(index);
            if let HostVal::Float { data, .. } = &value {
                if self.pool.spares.best_fit(data.len()).is_some() {
                    return;
                }
            }
        }
        self.pool.recycle(value);
    }

    fn input_buffer(&mut self, slot: usize, values: Cow<'_, [f32]>) -> Vec<f32> {
        match values {
            Cow::Borrowed(span) => {
                let mut buffer = self.pool.spares.take(span.len());
                buffer.clear();
                buffer.extend_from_slice(span);
                buffer
            }
            Cow::Owned(buffer) => {
                self.materialized.push(slot);
                buffer
            }
        }
    }

    pub(in crate::onnx) fn bind_inputs<B: ComputeBackend>(
        &mut self,
        plan: &CompiledGraph,
        inputs: &[(&str, OnnxValue<B>)],
        backend: &B,
    ) -> OnnxResult<()> {
        self.prepare_slots(plan.num_slots);
        for (name, value) in inputs {
            if let Some(pos) = plan.input_names.iter().position(|n| n == name) {
                let slot = plan.input_slots[pos];
                if let Some(previous) = self.slots[slot].take() {
                    self.recycle_slot(slot, previous);
                }
                let shape = SmallShape::from_slice(value.shape());
                let host = match value {
                    OnnxValue::Float(tensor) => {
                        let values = tensor
                            .host_cow_on(backend)
                            .map_err(|error| OnnxError::Backend(format!("{error:?}")))?;
                        HostVal::Float {
                            data: self.input_buffer(slot, values),
                            shape,
                        }
                    }
                    OnnxValue::Int64 { data, .. } => HostVal::Int64 {
                        data: data.clone(),
                        shape,
                    },
                    OnnxValue::Float64 { data, .. } => HostVal::Float64 {
                        data: data.clone(),
                        shape,
                    },
                };
                self.slots[slot] = Some(host);
            }
        }
        Ok(())
    }
}
