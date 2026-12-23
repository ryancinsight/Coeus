use crate::backend::{try_get_wgpu_context, WgpuBackend, WgpuBackendError};

impl coeus_ops::BatchControlOps for WgpuBackend {
    fn with_batch<R>(
        &self,
        f: impl FnOnce(&Self) -> Result<R, Self::Error>,
    ) -> Result<R, Self::Error> {
        let context = try_get_wgpu_context()
            .map_err(|source| WgpuBackendError::dispatch("with_batch", source))?;
        let guard = context.hephaestus_device.begin_batch();
        let result = f(self);
        let end_result = guard.finish();
        match (result, end_result) {
            (Ok(value), Ok(())) => Ok(value),
            (Ok(_), Err(source)) => Err(WgpuBackendError::dispatch("with_batch", source)),
            (Err(err), Ok(())) => Err(err),
            (Err(inner_err), Err(flush_err)) => Err(WgpuBackendError::dispatch(
                "with_batch",
                hephaestus_core::HephaestusError::DispatchFailed {
                    message: format!("{inner_err} (batch flush also failed: {flush_err})"),
                },
            )),
        }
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
