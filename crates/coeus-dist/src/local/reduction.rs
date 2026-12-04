//! Rank-ordered staged reductions for the thread-local transport.

use super::{LocalCommunicator, StagingSlot};
use crate::communicator::CollectiveError;
use crate::host_access::{copy_host_slice_to_tensor, get_tensor_host_data};
use crate::ops::{fold_into, ReduceOpTag};
use coeus_core::{ComputeBackend, Scalar};
use coeus_tensor::Tensor;
use std::convert::Infallible;
use std::sync::Arc;

impl LocalCommunicator {
    pub(super) fn reduce_staged<T: Scalar, B: ComputeBackend, Op: ReduceOpTag, const ALL: bool>(
        &self,
        tensor: &mut Tensor<T, B>,
        root: usize,
        backend: &B,
    ) -> Result<(), CollectiveError<Infallible, B::Error>> {
        let numel = tensor.numel();
        if numel == 0 {
            return Ok(());
        }
        let collective = if ALL { "all_reduce" } else { "reduce" };
        let input = get_tensor_host_data(tensor, backend)
            .map_err(CollectiveError::Backend)?
            .into_owned();
        self.shared
            .buffers
            .lock()
            .expect("invariant: local staging lock is not poisoned")[self.rank] =
            Some(Arc::new(input));
        self.shared.barrier.wait();

        let mut result = None;
        if self.rank == root {
            let mut slots = self
                .shared
                .buffers
                .lock()
                .expect("invariant: local staging lock is not poisoned");
            // Rank zero is the seed even when a different rank receives the
            // result. Its staging Vec is still exclusively owned, so the
            // original left fold can run in place in ascending rank order.
            let mut seed = take_payload::<T>(&mut slots[0], 0, collective);
            let reduced = Arc::get_mut(&mut seed).expect("invariant: staging seed is unique");
            Self::assert_numel(reduced.len(), numel, 0, collective);
            for (rank, slot) in slots.iter_mut().enumerate().skip(1) {
                let contribution = Self::slot_vec_ref::<T>(slot, rank, collective);
                Self::assert_numel(contribution.len(), numel, rank, collective);
                fold_into::<T, Op>(reduced, contribution);
                *slot = None;
            }
            if ALL {
                slots.fill(Some(seed));
            } else {
                result = Some(seed);
            }
        }
        self.shared.barrier.wait();

        // Each rank removes its own reference before another collective,
        // such as scatter, can publish to all slots. Device copies run
        // outside the staging lock after the round is closed.
        if ALL {
            {
                let mut slots = self
                    .shared
                    .buffers
                    .lock()
                    .expect("invariant: local staging lock is not poisoned");
                result = Some(take_payload::<T>(
                    &mut slots[self.rank],
                    self.rank,
                    collective,
                ));
            }
            self.shared.barrier.wait();
        }
        if let Some(result) = result {
            copy_host_slice_to_tensor(&result, tensor, backend)
                .map_err(CollectiveError::Backend)?;
        }
        Ok(())
    }
}

fn take_payload<T: Scalar>(
    slot: &mut StagingSlot,
    rank: usize,
    collective: &'static str,
) -> Arc<Vec<T>> {
    slot.take()
        .unwrap_or_else(|| panic!("{collective}: missing staging payload for rank {rank}"))
        .downcast()
        .unwrap_or_else(|_| {
            panic!(
                "{collective}: staging payload type mismatch on rank {rank}; expected {}",
                std::any::type_name::<Vec<T>>()
            )
        })
}
