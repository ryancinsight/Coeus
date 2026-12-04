//! Reverse-mode autograd nodes for the Apollo-backed FFTs.
//!
//! One leaf per rank plus the energy node, mirroring the `fft`/`fft2d`/
//! `fft3d` kernel split: `nodes1d`, `nodes2d`, `nodes3d`, `nodesrfftn`,
//! `nodesdct`, `nodesdst`, `nodesdctn`, `energy`.

mod energy;
mod nodes1d;
mod nodes2d;
mod nodes3d;
mod nodesdct;
mod nodesdctn;
mod nodesdctn3;
mod nodesdst;
mod nodesrfftn;

pub use energy::fft_energy;
pub use nodes1d::{fft_1d_var, ifft_1d_var, Fft1DNode, Ifft1DNode};
pub use nodes2d::{fft_2d_var, ifft_2d_var, Fft2DNode, Ifft2DNode};
pub use nodes3d::{fft_3d_var, ifft_3d_var, Fft3DNode, Ifft3DNode};
pub use nodesdct::{
    dct2_var, dct3_var, idct2_var, idct3_var, Dct2Node, Dct3Node, Idct2Node, Idct3Node,
};
pub use nodesdctn::{
    dct2_2d_var, dct3_2d_var, dst2_2d_var, dst3_2d_var, idct2_2d_var, idct3_2d_var, idst2_2d_var,
    idst3_2d_var, Dct2N2Node, Dct3N2Node, Dst2N2Node, Dst3N2Node, Idct2N2Node, Idct3N2Node,
    Idst2N2Node, Idst3N2Node,
};
pub use nodesdctn3::{
    dct2_3d_var, dct3_3d_var, dst2_3d_var, dst3_3d_var, idct2_3d_var, idct3_3d_var, idst2_3d_var,
    idst3_3d_var, Dct2N3Node, Dct3N3Node, Dst2N3Node, Dst3N3Node, Idct2N3Node, Idct3N3Node,
    Idst2N3Node, Idst3N3Node,
};
pub use nodesdst::{
    dst2_var, dst3_var, idst2_var, idst3_var, Dst2Node, Dst3Node, Idst2Node, Idst3Node,
};
pub use nodesrfftn::{
    irfft_2d_var, irfft_3d_var, rfft_2d_var, rfft_3d_var, Irfft2DNode, Irfft3DNode, Rfft2DNode,
    Rfft3DNode,
};
