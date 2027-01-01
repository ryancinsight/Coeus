//! Workspace allocation, best-fit checkout and bounded admission.
use super::HostVal;
use std::collections::VecDeque;

/// Idle buffers in oldest-to-newest retirement order. The existing limit
/// bounds the number of allocations, not their individual byte lengths.
/// Removing a match preserves the order of every surviving buffer. At
/// saturation, popping before insertion keeps the count at most LIMIT,
/// without a transient queue growth. Only Vec descriptors move.
#[derive(Default)]
pub(super) struct Spares<T> {
    idle: VecDeque<Vec<T>>,
}

impl<T> Spares<T> {
    const LIMIT: usize = 24;

    pub(super) fn best_fit(&self, len: usize) -> Option<usize> {
        let upper = len.saturating_mul(4).max(4096);
        self.idle
            .iter()
            .enumerate()
            .rev()
            .filter(|(_, buffer)| (len..=upper).contains(&buffer.capacity()))
            .min_by_key(|(_, buffer)| buffer.capacity())
            .map(|(index, _)| index)
    }

    pub(super) fn take(&mut self, len: usize) -> Vec<T> {
        self.best_fit(len)
            .and_then(|index| self.idle.remove(index))
            .unwrap_or_else(|| Vec::with_capacity(len))
    }

    fn put(&mut self, buffer: Vec<T>) {
        if buffer.capacity() == 0 {
            return;
        }
        if self.idle.len() == Self::LIMIT {
            self.idle.pop_front();
        }
        self.idle.push_back(buffer);
    }
}

/// Reusable activation and scratch buffer pool disjoint from slot storage.
#[derive(Default)]
pub(in crate::onnx) struct BufferPool {
    pub(super) spares: Spares<f32>,
    pub(in crate::onnx) im2col: Vec<f32>,
    pub(in crate::onnx) packed_b: Vec<f32>,
}

impl BufferPool {
    /// Borrow a pooled `Vec<f32>` resized to `len` (filled with `fill` when growing/reused).
    pub(in crate::onnx) fn take_filled(&mut self, len: usize, fill: f32) -> Vec<f32> {
        let mut buf = self.spares.take(len);
        buf.clear();
        buf.resize(len, fill);
        buf
    }

    /// Borrow a pooled `Vec<f32>` of length `len` whose contents the caller will completely overwrite.
    pub(in crate::onnx) fn take_for_overwrite(&mut self, len: usize) -> Vec<f32> {
        let mut buf = self.spares.take(len);
        if buf.len() < len {
            buf.resize(len, 0.0);
        } else {
            buf.truncate(len);
        }
        buf
    }

    /// Retire in release order. Only idle allocations are eligible victims.
    pub(in crate::onnx) fn recycle(&mut self, val: HostVal) {
        if let HostVal::Float { data, .. } = val {
            self.spares.put(data);
        }
    }
}
