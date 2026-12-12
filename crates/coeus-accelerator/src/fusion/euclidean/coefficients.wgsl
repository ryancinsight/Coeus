@group(0) @binding(0) var<storage, read> scale: array<f32>;
@group(0) @binding(1) var<storage, read> squares: array<f32>;
@group(0) @binding(2) var<storage, read> seed: array<f32>;
@group(0) @binding(3) var<storage, read_write> factors: array<vec4<f32>>;
@group(0) @binding(4) var<uniform> shape: vec4<u32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= shape.y) { return; }
    let g = seed[i];
    let raw = scale[i];
    let m = select(1.0, raw, raw > 0.0 && raw < bitcast<f32>(0x7f800000u));
    let root = sqrt(select(squares[i], 1.0, squares[i] == 0.0));
    // Split m and g by a common power of two. With exponent bias 127,
    // q <= 2^126 and q <= m * 2^126 for normal m, so m/q stays normal.
    // For |g| >= 1, q <= |g|. No rounded g/m then multiplies a dominant x.
    let e = min(bitcast<u32>(abs(g)) >> 23u, (bitcast<u32>(m) >> 23u) + 126u);
    let q = bitcast<f32>(clamp(e, 127u, 253u) << 23u);
    factors[i] = vec4<f32>(m / q, g / q, root, q);
}
