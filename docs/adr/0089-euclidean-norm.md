# 0089 — Shared Euclidean reduction and pullback

## Status

Proposed

**[arch]** · [Coeus #747](https://github.com/ryancinsight/Coeus/issues/747)

## Contract and alternatives

For a finite nonzero vector, differentiating the square root of the inner
product gives the vector divided by its length. At zero the subdifferential
is the closed unit ball by Cauchy–Schwarz. Choose its minimum-norm member
zero. Multiply each slice by its own output cotangent and add the result
to the input gradient. Preserve logical order, shape, graph names and
non-Euclidean orders.

A guard on the old division fixes the origin but cannot recover a rounded
square. Arithmetic masking can also propagate a discarded NaN. Delegating
to the generic power path retains the same range failure and dispatches
power kernels. Specialize exact order two below both entry points.

## Decision

Keep the input by shared ownership and save only reduced-size tensors.
The sealed Float implementations use Hermes on CPU-addressable logical
slices. Contiguous inputs borrow their span. Other layouts can require
a compact copy. If a positive length is subnormal or infinity, reconstruct
finite factors for finite rows before differentiation. A normal rounded
length suffices on the ordinary host path. Reorder products on weak lanes
when weighting can restore an otherwise lost component.

On resident tensors, let m = max |x| and s = sum (x/m)^2. For a nonzero
finite row, 1 <= s <= n and the length is m sqrt(s). Use denominator one
for a zero scale or zero square sum before evaluating a quotient. Saving
m and s keeps the direction available even when the length overflows.
Compute (x/m) g / sqrt(s) with range-aware ordering. The binary32 WGSL
maps divide m and g by a common power of two so large seeds can rescue
weak components without overflowing the strongest component. Device
denormal handling and reduction rounding remain provider dependent.

The reduction and provider traits supply a primitive default. Metal and
WGPU use Hephaestus fusion and its multi-workgroup full reductions for
long vectors. A Hephaestus command stream computes four coefficients per
slice and applies them to the input in one submission. Cache prepared
pipelines per provider device, never tensor data. A strided operand is
compacted on device. Every node reads its actual output cotangent.
Errors propagate through the provider. There is no host readback on the
tracked device path. Existing scalar-returning APIs retain small-input
staging where applicable.

## Integration and verification

The trial pin uses [Hermes #367](https://github.com/ryancinsight/hermes/pull/367).
Qualify a released Hermes with the same range contract before packaging.
A registry dependency on 0.10.0 alone cannot guarantee that contract.
Review the provider extension and version classification before integration.
External backends inherit the default operations. The public tracked call
signatures stay unchanged.

Exercise the norm_range targets against exact signed singletons, scaled
Pythagorean triples, weighted mixed exponents, independent slices, shared
graphs and a nonzero accumulator. Compare finite ordinary cases with
PyTorch and extreme cases with homogeneous rescaling and analytic values.
Check physical devices, registry consumers and paired forward/backward
timings separately. The independent optimizer clipping accumulators and
matrix Frobenius APIs remain outside this change.
