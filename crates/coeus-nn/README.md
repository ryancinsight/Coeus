# coeus-nn

Neural-network layers and operators for [Coeus](../../README.md).

Layers are built on the `Module<T, B>` trait and compose differentiable
`Var` values from [`coeus-autograd`](../coeus-autograd/README.md).

## What is here

- **Linear and convolutional** — `Linear`, `Conv1d`, `Conv2d`, `Conv3d`.
- **Normalization** — `LayerNorm`, `RMSNorm`, `BatchNorm`, `GroupNorm`,
  `InstanceNorm`.
- **Attention and sequence** — multi-head attention with mask support,
  transformer encoder and decoder blocks, and RNN layers.
- **Pooling**, embeddings, and `SwiGLU`.
- **Activations**, including the parametric `PReLU`.
- **Losses**, parameter initialization, and `Sequential` composition.

## Documentation

API docs: <https://docs.rs/coeus-nn>

## License

Licensed under either of [Apache License, Version 2.0](../../LICENSE-APACHE) or
[MIT license](../../LICENSE-MIT) at your option.

## ONNX input storage

With the `onnx` feature, `run_with_workspace` copies borrowed float spans into an independently owned activation, reusing eligible capacity. When a tensor read materializes logical elements, the workspace takes that vector directly. Strided reads can still allocate on every invocation. Graph outputs and metadata may allocate separately.

The activation pool retains up to 24 idle float buffers. For a request of `n` elements it takes the smallest capacity in `[n, max(4n, 4096)]`, preferring the most recently returned buffer on ties. At capacity, returning a new buffer evicts the oldest idle one. A materialized input can be discarded when a suitable spare already exists. This limit excludes live activations and operator scratch space. Drop the workspace to release retained capacity.

## ONNX parity

The [real-model harness](tests/onnx_real_models.rs) checks YuNet and FaceMesh on the sequential and Moirai backends. Its default tests cover malformed fixtures and the error boundary without checkpoints. The opt-in test requires model files and OpenCV reference manifests with one input, a positive median time in milliseconds and one output per graph name. Payloads contain finite little-endian binary32 values in logical order.

Each timed inference uses the same workspace. Validation runs after the clock stops and requires each absolute error divided by the larger of one and the reference magnitude to be strictly below 0.0001. The harness then reverses the input, checks that the result differs from the original and compares it bitwise to a fresh run on the same backend. Finally it restores the original input and repeats the OpenCV comparison.
