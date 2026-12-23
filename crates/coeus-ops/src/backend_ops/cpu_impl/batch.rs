use crate::{BatchControlOps, CpuBackend};

impl<B: CpuBackend> BatchControlOps for B {}
