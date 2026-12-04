//! Differentiable 1-D, 2-D and 3-D FFT for Coeus, routed through the Atlas-owned Apollo FFT library.
//!
//! Apollo owns the FFT itself (core slice/array transforms); this crate is Coeus's
//! **autograd for Apollo's FFT** — it wraps `apollo-fft`'s core transforms
//! into tensor-level `fft_1d`/`ifft_1d`, `fft_2d`/`ifft_2d`,
//! `fft_3d`/`ifft_3d`, `rfft_1d`/`irfft_1d` and `rfft_2d`/`irfft_2d`/
//! `rfft_3d`/`irfft_3d`, the Makhoul-composed `dct2`/`dct3` pair with their
//! scaled inverses, plus the reverse-mode
//! nodes, building on the [`coeus_autograd`] engine ([`coeus_autograd::Var`],
//! [`coeus_autograd::BackwardNode`], [`coeus_autograd::GradBuffer]). No dependency on `rustfft`.
//!
//! # Numerical contract
//! [`fft_1d`] computes the unnormalized forward DFT; [`ifft_1d`] the `1/N`-normalized
//! inverse, so `ifft_1d(fft_1d(x)) == x` up to floating-point rounding.
//! [`fft_2d`] computes the unnormalized 2-D DFT; [`ifft_2d`] the `1/(nx·ny)`-normalized
//! inverse. [`fft_3d`] computes the unnormalized 3-D DFT; [`ifft_3d`] the
//! `1/(nx·ny·nz)`-normalized inverse. [`rfft_1d`] returns the `n/2 + 1`
//! independent bins of a real spectrum; [`irfft_1d`] inverts them.
//! [`rfft_2d`]/[`rfft_3d`] return the `[nx, ny/2 + 1]`/`[nx, ny, nz/2 + 1]`
//! independent bins; [`irfft_2d`]/[`irfft_3d`] invert them.
//! [`dct2`] computes the unnormalized DCT-II; [`idct2`] inverts it as
//! `(2/N)·dct3`. [`dct3`] computes the halved-zero DCT-III; [`idct3`]
//! inverts it as `(2/N)·dct2`. [`dst2`] computes the unnormalized DST-II;
//! [`idst2`] inverts it as `(2/N)·dst3`. [`dst3`] computes the halved-last
//! DST-III; [`idst3`] inverts it as `(2/N)·dst2`. The separable 2-D forms
//! ([`dct2_2d`]/[`dct3_2d`]/[`dst2_2d`]/[`dst3_2d`]) and 3-D forms
//! ([`dct2_3d`]/[`dct3_3d`]/[`dst2_3d`]/[`dst3_3d`]) apply the 1-D kernels
//! row-then-column (then fiber).
//! FFT/IFFT form an adjoint pair in every rank, giving the gradient
//! rules encoded in the backward nodes; the DCT/DST pairs' backward routes
//! through the sibling transform with the transpose's diagonal scale.

// ── Coeus FFT ──
// Apollo-backed FFT autograd for Coeus tensors.
#![deny(missing_docs)]
#![forbid(unsafe_code)]

mod autograd;
mod dct;
mod dctn;
mod dctn3;
mod dst;
mod fft;
mod fft2d;
mod fft3d;
mod ffthalf;
mod rfftn;

pub use autograd::{
    dct2_2d_var, dct2_3d_var, dct2_var, dct3_2d_var, dct3_3d_var, dct3_var, dst2_2d_var,
    dst2_3d_var, dst2_var, dst3_2d_var, dst3_3d_var, dst3_var, fft_1d_var, fft_2d_var, fft_3d_var,
    fft_energy, idct2_2d_var, idct2_3d_var, idct2_var, idct3_2d_var, idct3_3d_var, idct3_var,
    idst2_2d_var, idst2_3d_var, idst2_var, idst3_2d_var, idst3_3d_var, idst3_var, ifft_1d_var,
    ifft_2d_var, ifft_3d_var, irfft_2d_var, irfft_3d_var, rfft_2d_var, rfft_3d_var, Dct2N2Node,
    Dct2N3Node, Dct2Node, Dct3N2Node, Dct3N3Node, Dct3Node, Dst2N2Node, Dst2N3Node, Dst2Node,
    Dst3N2Node, Dst3N3Node, Dst3Node, Fft1DNode, Fft2DNode, Fft3DNode, Idct2N2Node, Idct2N3Node,
    Idct2Node, Idct3N2Node, Idct3N3Node, Idct3Node, Idst2N2Node, Idst2N3Node, Idst2Node,
    Idst3N2Node, Idst3N3Node, Idst3Node, Ifft1DNode, Ifft2DNode, Ifft3DNode, Irfft2DNode,
    Irfft3DNode, Rfft2DNode, Rfft3DNode,
};
pub use dct::{dct2, dct3, idct2, idct3, DctScalar};
pub use dctn::{
    dct2_2d, dct3_2d, dst2_2d, dst3_2d, idct2_2d, idct3_2d, idst2_2d, idst3_2d, DctDst2DScalar,
};
pub use dctn3::{
    dct2_3d, dct3_3d, dst2_3d, dst3_3d, idct2_3d, idct3_3d, idst2_3d, idst3_3d, DctDst3DScalar,
};
pub use dst::{dst2, dst3, idst2, idst3, DstScalar};
pub use fft::{fft_1d, ifft_1d, FftScalar};
pub use fft2d::{fft_2d, ifft_2d, Fft2DScalar};
pub use fft3d::{fft_3d, ifft_3d, Fft3DScalar};
pub use ffthalf::{
    irfft_1d, irfft_1d_var, rfft_1d, rfft_1d_var, FftHalfScalar, Irfft1DNode, Rfft1DNode,
};
pub use rfftn::{irfft_2d, irfft_3d, rfft_2d, rfft_3d, FftHalfNdScalar};
