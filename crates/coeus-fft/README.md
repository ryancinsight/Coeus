# coeus-fft

FFT integration for [Coeus](../../README.md) through
[Apollo](https://github.com/ryancinsight/apollo).

A thin integration layer. Coeus owns no FFT math: every transform is computed
by `apollo-fft`, which is a hard, non-optional dependency of this crate.

## What is here

- `fft_1d` — the unnormalized forward DFT of a real signal.
- `ifft_1d` — the real part of the `1/N`-normalized inverse of a full
  complex spectrum. Conjugate-symmetric spectra take Apollo's real split
  when the length permits. Other spectra use the full inverse.
- `fft_1d_var` / `ifft_1d_var` — the differentiable forms, with the
  `Fft1DNode` and `Ifft1DNode` autograd nodes.
- `fft_energy`.

The spectral wrappers share Tensor's host view. Read-only transforms
borrow contiguous CPU storage, including offset views. Strided CPU views
materialize once in logical order. Transforms that overwrite input scratch
obtain owned values. Device-backed inputs stage through the backend.

## Documentation

API docs: <https://docs.rs/coeus-fft>

## License

Licensed under either of [Apache License, Version 2.0](../../LICENSE-APACHE) or
[MIT license](../../LICENSE-MIT) at your option.
