//! Bind logical tensor views to independently owned graph activations.
use super::{BufferPool, CompiledGraph, HostVal, OnnxWorkspace, SmallShape};
use crate::onnx::{OnnxError, OnnxResult, OnnxValue};
use coeus_core::ComputeBackend;
use std::borrow::Cow;

impl BufferPool {
    /// A slot must outlive this call without borrowing caller storage.
    /// A borrowed span needs one copy. A materialized view already owns
    /// exactly the logical elements, so transfer its allocation directly.
    fn input_buffer(&mut self, values: Cow<'_, [f32]>) -> Vec<f32> {
        match values {
            Cow::Borrowed(span) => {
                let mut buffer = self.take_f32_raw(span.len());
                buffer.clear();
                buffer.extend_from_slice(span);
                buffer
            }
            Cow::Owned(buffer) => {
                // Replace one equal-capacity spare on recycling. A smaller
                // transpose must not evict storage for a larger borrowed feed.
                if let Some(index) = self
                    .free_f32
                    .iter()
                    .position(|spare| spare.capacity() == buffer.capacity())
                {
                    self.free_f32.swap_remove(index);
                }
                buffer
            }
        }
    }
}

impl OnnxWorkspace {
    pub(in crate::onnx) fn bind_inputs<B: ComputeBackend>(
        &mut self,
        plan: &CompiledGraph,
        inputs: &[(&str, OnnxValue<B>)],
        backend: &B,
    ) -> OnnxResult<()> {
        self.prepare_slots(plan.num_slots);
        for (name, value) in inputs {
            if let Some(pos) = plan.input_names.iter().position(|n| n == name) {
                let shape = SmallShape::from_slice(value.shape());
                let host = match value {
                    OnnxValue::Float(tensor) => {
                        let values = tensor
                            .host_cow_on(backend)
                            .map_err(|error| OnnxError::Backend(format!("{error:?}")))?;
                        HostVal::Float {
                            data: self.pool.input_buffer(values),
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
                self.slots[plan.input_slots[pos]] = Some(host);
            }
        }
        Ok(())
    }
}
