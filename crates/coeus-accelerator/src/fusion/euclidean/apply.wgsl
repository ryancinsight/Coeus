@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read> factors: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;
@group(0) @binding(3) var<uniform> shape: vec4<u32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= shape.x) { return; }
    // Strip the reduced coordinate from the contiguous logical index.
    let row = (i / shape.w / shape.z) * shape.w + i % shape.w;
    let f = factors[row];
    let x = input[i];
    let q = f.w;
    // Reconstruct the exact powers-of-two transfers for a maximal
    // component. Its signed ratio is exactly one before the final root.
    if (abs(x) == f.x * q) {
        output[i] = (sign(x) * (f.y * q)) / f.z;
        return;
    }
    // Keep the reciprocal normal on devices that flush subnormals.
    let shrink = select(1.0, 0.25, f.x > bitcast<f32>(0x7e800000u));
    // |x| <= m implies |x / (m/q)| <= q. Enforce this bound before
    // weighting even when reciprocal multiplication rounds outwards.
    let ratio = clamp((x * shrink) / (f.x * shrink), -q, q);
    output[i] = (ratio * f.y) / f.z;
}
