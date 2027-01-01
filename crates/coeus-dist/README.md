# coeus-dist

Collective communication for [Coeus](../../README.md).

Provides the `Communicator` trait and two host-side implementations for
distributing tensor work.

## What is here

- `Communicator` — the collective-operation trait; each collective returns
  the implementation's `Error` type.
- `LocalCommunicator` — a thread-based implementation for single-process
  multi-worker runs.
- A TCP implementation providing collectives and mesh setup using Moirai I/O. The runtime supplies the streams, extension traits, timeouts and retry sleeps through its async feature. The mesh uses the same runtime for blocking on these operations and joining workers at shutdown.
- Reduce-operation tags: `Sum`, `Max`, `Min`, `Product`.
- `synchronize_gradients` for data-parallel training.

## Scope

Both implementations run collectives on the host. Ranks must agree on the
collective, root, scalar and element count at each step. Thread-local ranks
participate through the shared barriers. TCP validates element counts and
reports typed transport failures under configured deadlines. Equivalent
TCP message sequences can occur for different operations, so callers must
coordinate the operation and root.

Collective reads share Tensor's logical host view. Contiguous CPU views
borrow their logical span and strided CPU views compact directly into a
payload. Reduction staging owns its buffers where ranks share or mutate
the values. Local scatter publishes one owned payload per rank. The
receiver takes that payload before the next collective reuses the slots.

## Documentation

API docs: <https://docs.rs/coeus-dist>

## License

Licensed under either of [Apache License, Version 2.0](../../LICENSE-APACHE) or
[MIT license](../../LICENSE-MIT) at your option.
