//! Apollo-backed FFT, half-spectrum FFT, DCT and DST values.
//!
//! One leaf per transform family, wired by `#[path]` into one integration
//! binary: `fft` (full-complex transforms), `rfft` (half-spectrum),
//! `dct`/`dst` (1-D trigonometric), `dctn` (separable 2-D),
//! `dctn3` (separable 3-D).

#[path = "fft/fft.rs"]
mod fft;

#[path = "fft/rfft.rs"]
mod rfft;

#[path = "fft/dct.rs"]
mod dct;

#[path = "fft/dst.rs"]
mod dst;

#[path = "fft/dctn.rs"]
mod dctn;

#[path = "fft/dctn3.rs"]
mod dctn3;
