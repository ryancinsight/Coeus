//! Optional deferred command-encoder batching control trait.

use coeus_core::ComputeBackend;

/// Optional deferred command-encoder batching control for GPU backends.
///
/// Backends without deferred command-encoder batching inherit the default no-op
/// implementations, executing `f(self)` immediately.
pub trait BatchControlOps: ComputeBackend {
    /// Execute `f` inside a deferred command-encoder batching scope and flush
    /// when the outermost scope completes (even if `f` returns an error).
    ///
    /// # Errors
    ///
    /// Returns the error produced by `f`, or the flush error if `f` succeeded
    /// and flushing the outermost batch failed.
    fn with_batch<R>(
        &self,
        f: impl FnOnce(&Self) -> Result<R, Self::Error>,
    ) -> Result<R, Self::Error> {
        f(self)
    }

    /// Flush any pending deferred command-encoder batch without closing active
    /// batch scopes.
    ///
    /// # Errors
    ///
    /// Returns any backend submission or validation error reported by the flush.
    fn flush_batch(&self) -> Result<(), Self::Error> {
        Ok(())
    }
}
