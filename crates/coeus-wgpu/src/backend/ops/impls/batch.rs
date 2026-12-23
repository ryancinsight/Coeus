use crate::backend::{try_get_wgpu_context, WgpuBackend, WgpuBackendError};

impl coeus_ops::BatchControlOps for WgpuBackend {
    fn with_batch<R>(
        &self,
        f: impl FnOnce(&Self) -> Result<R, Self::Error>,
    ) -> Result<R, Self::Error> {
        // WORKAROUND(hephaestus-wgpu 0.39.0): `elementwise_seam::dispatch_prepared`
        // (and `elementwise::encode_elementwise`, `fusion::dispatch`, `reduction::dispatch`)
        // pass `[]` to `WgpuDevice::submit_or_batch`, recycling pooled uniform buffers
        // before the deferred encoder submits. Re-enable `begin_batch()` / `finish()`
        // once hephaestus-wgpu retains prepared uniform buffers until after submit.
        let _context = try_get_wgpu_context()
            .map_err(|source| WgpuBackendError::dispatch("with_batch", source))?;
        f(self)
    }

    fn flush_batch(&self) -> Result<(), Self::Error> {
        let context = try_get_wgpu_context()
            .map_err(|source| WgpuBackendError::dispatch("flush_batch", source))?;
        context
            .hephaestus_device
            .flush_batch()
            .map_err(|source| WgpuBackendError::dispatch("flush_batch", source))
    }
}
