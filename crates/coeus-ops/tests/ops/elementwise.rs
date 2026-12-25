//! Elementwise backend and precision differential tests.

#[path = "elementwise/binary_simd_diff.rs"]
mod binary_simd_diff;
#[path = "elementwise/half_precision_diff.rs"]
mod half_precision_diff;
#[path = "elementwise/inplace_strided_and_embedding.rs"]
mod inplace_strided_and_embedding;
