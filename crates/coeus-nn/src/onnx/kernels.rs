//! High-performance CPU kernels for Coeus ONNX inference.
//!
//! Provides:
//! - Zero-barrier `moirai`-parallel BLIS-style `f32` GEMM with hardware FMA microkernels
//!   (`8x12`/`4x12`/`2x12`/`1x12` AArch64 NEON, `6x16` x86_64 AVX2+FMA, `4x16` portable fallback)
//!   and fused bias + residual + activation.
//! - Direct `3x3 stride=2 group=1` convolution (no `im2col`, no `pack_b`) with NEON `vld2q_f32`
//!   for RGB (`c_in == 3`) stem layers.
//! - Specialized `3x3` depthwise convolutions (`stride = 1` with `vextq_f32` sliding-window loads,
//!   and `stride = 2` with `vld2q_f32`) with fused epilogue.
//! - Workspace-reusing `im2col`, NEON `MaxPool 2x2 s=2`, blocked `NCHW -> NHWC` transpose,
//!   and fast contiguous elementwise ops.

use std::sync::Arc;

/// Fused post-convolution / post-GEMM activation applied in-register before storing.
#[derive(Clone)]
pub(super) enum FusedActivation {
    /// No activation.
    None,
    /// Elementwise `Relu` preserving `NaN` (`if v <= 0.0 { 0.0 } else { v }`).
    Relu,
    /// Per-channel `PRelu` (`[c_out]` slopes; `if v >= 0.0 { v } else { v * slope[c] }`).
    PReluChannel(Arc<[f32]>),
    /// Elementwise `Clip` (`min(max(v, min_v), max_v)` preserving `NaN`).
    Clip { min: f32, max: f32 },
}

/// Register-tile row height for pre-packed `A` panels.
#[cfg(target_arch = "aarch64")]
pub(super) const GEMM_MR: usize = 8;
/// Register-tile row height for pre-packed `A` panels.
#[cfg(all(not(target_arch = "aarch64"), target_arch = "x86_64"))]
pub(super) const GEMM_MR: usize = 6;
/// Register-tile row height for pre-packed `A` panels.
#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
pub(super) const GEMM_MR: usize = 4;

/// Register-tile column width for `B` strips.
#[cfg(target_arch = "aarch64")]
pub(super) const GEMM_NR: usize = 12;
/// Register-tile column width for `B` strips.
#[cfg(not(target_arch = "aarch64"))]
pub(super) const GEMM_NR: usize = 16;

/// Depth blocking factor (`K` tile size) for L1D/L2 cache residency.
pub(super) const GEMM_KC: usize = 256;
/// Column blocking factor (`N` tile size, divisible by both 12 and 16).
pub(super) const GEMM_NC: usize = 192;

#[inline]
pub(super) fn apply_act_scalar(v: f32, act: &FusedActivation, ch: usize) -> f32 {
    match act {
        FusedActivation::None => v,
        FusedActivation::Relu => {
            if v <= 0.0 {
                0.0
            } else {
                v
            }
        }
        FusedActivation::PReluChannel(slopes) => {
            if v >= 0.0 {
                v
            } else {
                v * slopes[ch]
            }
        }
        FusedActivation::Clip { min, max } => {
            let mut r = v;
            if r < *min {
                r = *min;
            }
            if r > *max {
                r = *max;
            }
            r
        }
    }
}

/// Pre-pack row-major `A [m_dim, k_dim]` into `GEMM_MR`-row-interleaved panels `[m_panels, k_dim, GEMM_MR]`.
pub(super) fn pack_a_panels(a: &[f32], m_dim: usize, k_dim: usize) -> Vec<f32> {
    let m_panels = m_dim.div_ceil(GEMM_MR);
    let mut out = vec![0.0_f32; m_panels * k_dim * GEMM_MR];
    for mp in 0..m_panels {
        let m0 = mp * GEMM_MR;
        let mr = (m_dim - m0).min(GEMM_MR);
        let dst = &mut out[mp * k_dim * GEMM_MR..(mp + 1) * k_dim * GEMM_MR];
        for k in 0..k_dim {
            let d_row = &mut dst[k * GEMM_MR..k * GEMM_MR + GEMM_MR];
            for r in 0..mr {
                d_row[r] = a[(m0 + r) * k_dim + k];
            }
        }
    }
    out
}

/// Execute fused GEMM: `C = act(A * B + bias + residual)`.
///
/// Uses a **single** `moirai` dispatch outside the `(j0, k0)` blocking loops so every worker
/// writes its disjoint `[m0..m0+mr, 0..n_dim]` panel with zero threadpool barriers and zero
/// `pack_b` memory copies.
#[allow(clippy::too_many_arguments)]
pub(super) fn gemm_f32_fused(
    m_dim: usize,
    k_dim: usize,
    n_dim: usize,
    a_packed: &[f32],
    b: &[f32],
    bias: Option<&[f32]>,
    residual: Option<&[f32]>,
    act: &FusedActivation,
    c: &mut [f32],
    _packed_b_scratch: &mut Vec<f32>,
    num_threads: usize,
) {
    if m_dim == 0 || n_dim == 0 {
        return;
    }
    let m_panels = m_dim.div_ceil(GEMM_MR);
    let macs = m_dim.saturating_mul(n_dim).saturating_mul(k_dim);
    let use_parallel_m = num_threads > 1 && m_panels >= 2 && macs >= 262_144;

    if use_parallel_m {
        let chunk_len = GEMM_MR * n_dim;
        moirai::for_each_chunk_mut_enumerated_with::<moirai::AdaptiveWithThreshold<1>, _, _>(
            c,
            chunk_len,
            |mp, c_panel| {
                let m0 = mp * GEMM_MR;
                let mr = (m_dim - m0).min(GEMM_MR);
                let ap = &a_packed[mp * k_dim * GEMM_MR..(mp + 1) * k_dim * GEMM_MR];
                let res_panel = residual.map(|r| &r[m0 * n_dim..m0 * n_dim + mr * n_dim]);
                run_m_panel_all_k_n(m0, mr, k_dim, n_dim, ap, b, bias, res_panel, act, c_panel);
            },
        );
    } else {
        // On a single thread, block `j0 -> k0 -> mp` so every `M`-panel reuses the same
        // L1D/L2-resident `B[k0..k0+kc, j0..j0+nc]` tile before advancing across `n_dim`.
        let mut j0 = 0;
        while j0 < n_dim {
            let nc = (n_dim - j0).min(GEMM_NC);
            let mut k0 = 0;
            while k0 < k_dim {
                let kc = (k_dim - k0).min(GEMM_KC);
                let is_first = k0 == 0;
                let is_last = k0 + kc == k_dim;
                let b_sub = &b[k0 * n_dim..];
                for mp in 0..m_panels {
                    let m0 = mp * GEMM_MR;
                    let mr = (m_dim - m0).min(GEMM_MR);
                    let ap = &a_packed[mp * k_dim * GEMM_MR + k0 * GEMM_MR
                        ..mp * k_dim * GEMM_MR + (k0 + kc) * GEMM_MR];
                    let c_panel = &mut c[m0 * n_dim..(m0 + mr) * n_dim];
                    let res_panel = residual.map(|r| &r[m0 * n_dim..(m0 + mr) * n_dim]);
                    run_m_panel_direct_b(
                        m0, mr, kc, j0, nc, n_dim, ap, b_sub, bias, res_panel, act, is_first,
                        is_last, c_panel,
                    );
                }
                k0 += kc;
            }
            j0 += nc;
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn run_m_panel_all_k_n(
    m0: usize,
    mr: usize,
    k_dim: usize,
    n_dim: usize,
    ap_full: &[f32],
    b: &[f32],
    bias: Option<&[f32]>,
    res_panel: Option<&[f32]>,
    act: &FusedActivation,
    c_panel: &mut [f32],
) {
    let mut j0 = 0;
    while j0 < n_dim {
        let nc = (n_dim - j0).min(GEMM_NC);
        let mut k0 = 0;
        while k0 < k_dim {
            let kc = (k_dim - k0).min(GEMM_KC);
            let is_first = k0 == 0;
            let is_last = k0 + kc == k_dim;
            let ap = &ap_full[k0 * GEMM_MR..(k0 + kc) * GEMM_MR];
            let b_sub = &b[k0 * n_dim..];
            run_m_panel_direct_b(
                m0, mr, kc, j0, nc, n_dim, ap, b_sub, bias, res_panel, act, is_first, is_last,
                c_panel,
            );
            k0 += kc;
        }
        j0 += nc;
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn run_m_panel_direct_b(
    m0: usize,
    mr: usize,
    kc: usize,
    j0: usize,
    nc: usize,
    n_dim: usize,
    ap: &[f32],
    b_sub: &[f32],
    bias: Option<&[f32]>,
    res_panel: Option<&[f32]>,
    act: &FusedActivation,
    is_first: bool,
    is_last: bool,
    c_panel: &mut [f32],
) {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on AArch64 targets.
        unsafe {
            run_m_panel_neon_direct(
                m0, mr, kc, j0, nc, n_dim, ap, b_sub, bias, res_panel, act, is_first, is_last,
                c_panel,
            );
        }
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: runtime-guarded on AVX2 + FMA feature detection.
            unsafe {
                run_m_panel_avx2_direct(
                    m0, mr, kc, j0, nc, n_dim, ap, b_sub, bias, res_panel, act, is_first, is_last,
                    c_panel,
                );
            }
            return;
        }
    }
    #[allow(unreachable_code)]
    run_m_panel_scalar_direct(
        m0, mr, kc, j0, nc, n_dim, ap, b_sub, bias, res_panel, act, is_first, is_last, c_panel,
    );
}

#[allow(clippy::too_many_arguments)]
fn run_m_panel_scalar_direct(
    m0: usize,
    mr: usize,
    kc: usize,
    j0: usize,
    nc: usize,
    n_dim: usize,
    ap: &[f32],
    b_sub: &[f32],
    bias: Option<&[f32]>,
    res_panel: Option<&[f32]>,
    act: &FusedActivation,
    is_first: bool,
    is_last: bool,
    c_panel: &mut [f32],
) {
    let mut j_local = 0;
    while j_local < nc {
        let nr = (nc - j_local).min(GEMM_NR);
        let j = j0 + j_local;
        let mut acc = [[0.0_f32; GEMM_NR]; GEMM_MR];
        if !is_first {
            for r in 0..mr {
                acc[r][..nr].copy_from_slice(&c_panel[r * n_dim + j..r * n_dim + j + nr]);
            }
        }
        for k in 0..kc {
            let a_col = &ap[k * GEMM_MR..k * GEMM_MR + GEMM_MR];
            let b_row = &b_sub[k * n_dim + j..k * n_dim + j + nr];
            for r in 0..mr {
                let av = a_col[r];
                for lane in 0..nr {
                    acc[r][lane] = av.mul_add(b_row[lane], acc[r][lane]);
                }
            }
        }
        if is_last {
            for r in 0..mr {
                let bv = bias.map_or(0.0, |bs| bs[m0 + r]);
                let dst = &mut c_panel[r * n_dim + j..r * n_dim + j + nr];
                let res_row = res_panel.map(|rp| &rp[r * n_dim + j..r * n_dim + j + nr]);
                for lane in 0..nr {
                    let mut v = acc[r][lane] + bv;
                    if let Some(rr) = res_row {
                        v += rr[lane];
                    }
                    dst[lane] = apply_act_scalar(v, act, m0 + r);
                }
            }
        } else {
            for r in 0..mr {
                c_panel[r * n_dim + j..r * n_dim + j + nr].copy_from_slice(&acc[r][..nr]);
            }
        }
        j_local += nr;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline]
unsafe fn neon_apply_epilogue(
    mut v: std::arch::aarch64::float32x4_t,
    bias_v: std::arch::aarch64::float32x4_t,
    zero: std::arch::aarch64::float32x4_t,
    act: &FusedActivation,
    ch: usize,
) -> std::arch::aarch64::float32x4_t {
    use std::arch::aarch64::*;
    v = vaddq_f32(v, bias_v);
    match act {
        FusedActivation::None => v,
        FusedActivation::Relu => {
            // `vcleq_f32` is all-ones iff `v <= 0.0` (false for NaN), preserving NaN bit-for-bit.
            let mask = vcleq_f32(v, zero);
            vbslq_f32(mask, zero, v)
        }
        FusedActivation::PReluChannel(slopes) => {
            let s = vdupq_n_f32(slopes[ch]);
            let mask = vcgeq_f32(v, zero);
            vbslq_f32(mask, v, vmulq_f32(v, s))
        }
        FusedActivation::Clip { min, max } => {
            let min_v = vdupq_n_f32(*min);
            let max_v = vdupq_n_f32(*max);
            let lt = vcltq_f32(v, min_v);
            v = vbslq_f32(lt, min_v, v);
            let gt = vcgtq_f32(v, max_v);
            vbslq_f32(gt, max_v, v)
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments, clippy::similar_names)]
#[target_feature(enable = "neon")]
unsafe fn run_m_panel_neon_direct(
    m0: usize,
    mr: usize,
    kc: usize,
    j0: usize,
    nc: usize,
    n_dim: usize,
    ap: &[f32],
    b_sub: &[f32],
    bias: Option<&[f32]>,
    res_panel: Option<&[f32]>,
    act: &FusedActivation,
    is_first: bool,
    is_last: bool,
    c_panel: &mut [f32],
) {
    use std::arch::aarch64::*;
    let zero = vdupq_n_f32(0.0);
    let mut j_local = 0;

    // Fast NEON 12-column strips for `mr == 8`, `4`, `2`, `1` (covers YuNet heads co=1,4,10 too!).
    while j_local + 12 <= nc {
        let j = j0 + j_local;
        let b_base = b_sub.as_ptr().add(j);
        if mr == 8 {
            let (mut c00, mut c01, mut c02);
            let (mut c10, mut c11, mut c12);
            let (mut c20, mut c21, mut c22);
            let (mut c30, mut c31, mut c32);
            let (mut c40, mut c41, mut c42);
            let (mut c50, mut c51, mut c52);
            let (mut c60, mut c61, mut c62);
            let (mut c70, mut c71, mut c72);
            if is_first {
                c00 = zero;
                c01 = zero;
                c02 = zero;
                c10 = zero;
                c11 = zero;
                c12 = zero;
                c20 = zero;
                c21 = zero;
                c22 = zero;
                c30 = zero;
                c31 = zero;
                c32 = zero;
                c40 = zero;
                c41 = zero;
                c42 = zero;
                c50 = zero;
                c51 = zero;
                c52 = zero;
                c60 = zero;
                c61 = zero;
                c62 = zero;
                c70 = zero;
                c71 = zero;
                c72 = zero;
            } else {
                let cp = c_panel.as_ptr().add(j);
                c00 = vld1q_f32(cp);
                c01 = vld1q_f32(cp.add(4));
                c02 = vld1q_f32(cp.add(8));
                c10 = vld1q_f32(cp.add(n_dim));
                c11 = vld1q_f32(cp.add(n_dim + 4));
                c12 = vld1q_f32(cp.add(n_dim + 8));
                c20 = vld1q_f32(cp.add(2 * n_dim));
                c21 = vld1q_f32(cp.add(2 * n_dim + 4));
                c22 = vld1q_f32(cp.add(2 * n_dim + 8));
                c30 = vld1q_f32(cp.add(3 * n_dim));
                c31 = vld1q_f32(cp.add(3 * n_dim + 4));
                c32 = vld1q_f32(cp.add(3 * n_dim + 8));
                c40 = vld1q_f32(cp.add(4 * n_dim));
                c41 = vld1q_f32(cp.add(4 * n_dim + 4));
                c42 = vld1q_f32(cp.add(4 * n_dim + 8));
                c50 = vld1q_f32(cp.add(5 * n_dim));
                c51 = vld1q_f32(cp.add(5 * n_dim + 4));
                c52 = vld1q_f32(cp.add(5 * n_dim + 8));
                c60 = vld1q_f32(cp.add(6 * n_dim));
                c61 = vld1q_f32(cp.add(6 * n_dim + 4));
                c62 = vld1q_f32(cp.add(6 * n_dim + 8));
                c70 = vld1q_f32(cp.add(7 * n_dim));
                c71 = vld1q_f32(cp.add(7 * n_dim + 4));
                c72 = vld1q_f32(cp.add(7 * n_dim + 8));
            }
            let mut a_ptr = ap.as_ptr();
            let mut b_ptr = b_base;
            let mut k = 0;
            while k + 2 <= kc {
                let a0 = vld1q_f32(a_ptr);
                let a1 = vld1q_f32(a_ptr.add(4));
                let b0 = vld1q_f32(b_ptr);
                let b1 = vld1q_f32(b_ptr.add(4));
                let b2 = vld1q_f32(b_ptr.add(8));
                c00 = vfmaq_laneq_f32::<0>(c00, b0, a0);
                c01 = vfmaq_laneq_f32::<0>(c01, b1, a0);
                c02 = vfmaq_laneq_f32::<0>(c02, b2, a0);
                c10 = vfmaq_laneq_f32::<1>(c10, b0, a0);
                c11 = vfmaq_laneq_f32::<1>(c11, b1, a0);
                c12 = vfmaq_laneq_f32::<1>(c12, b2, a0);
                c20 = vfmaq_laneq_f32::<2>(c20, b0, a0);
                c21 = vfmaq_laneq_f32::<2>(c21, b1, a0);
                c22 = vfmaq_laneq_f32::<2>(c22, b2, a0);
                c30 = vfmaq_laneq_f32::<3>(c30, b0, a0);
                c31 = vfmaq_laneq_f32::<3>(c31, b1, a0);
                c32 = vfmaq_laneq_f32::<3>(c32, b2, a0);
                c40 = vfmaq_laneq_f32::<0>(c40, b0, a1);
                c41 = vfmaq_laneq_f32::<0>(c41, b1, a1);
                c42 = vfmaq_laneq_f32::<0>(c42, b2, a1);
                c50 = vfmaq_laneq_f32::<1>(c50, b0, a1);
                c51 = vfmaq_laneq_f32::<1>(c51, b1, a1);
                c52 = vfmaq_laneq_f32::<1>(c52, b2, a1);
                c60 = vfmaq_laneq_f32::<2>(c60, b0, a1);
                c61 = vfmaq_laneq_f32::<2>(c61, b1, a1);
                c62 = vfmaq_laneq_f32::<2>(c62, b2, a1);
                c70 = vfmaq_laneq_f32::<3>(c70, b0, a1);
                c71 = vfmaq_laneq_f32::<3>(c71, b1, a1);
                c72 = vfmaq_laneq_f32::<3>(c72, b2, a1);

                let a2 = vld1q_f32(a_ptr.add(8));
                let a3 = vld1q_f32(a_ptr.add(12));
                let bn = b_ptr.add(n_dim);
                let b0 = vld1q_f32(bn);
                let b1 = vld1q_f32(bn.add(4));
                let b2 = vld1q_f32(bn.add(8));
                c00 = vfmaq_laneq_f32::<0>(c00, b0, a2);
                c01 = vfmaq_laneq_f32::<0>(c01, b1, a2);
                c02 = vfmaq_laneq_f32::<0>(c02, b2, a2);
                c10 = vfmaq_laneq_f32::<1>(c10, b0, a2);
                c11 = vfmaq_laneq_f32::<1>(c11, b1, a2);
                c12 = vfmaq_laneq_f32::<1>(c12, b2, a2);
                c20 = vfmaq_laneq_f32::<2>(c20, b0, a2);
                c21 = vfmaq_laneq_f32::<2>(c21, b1, a2);
                c22 = vfmaq_laneq_f32::<2>(c22, b2, a2);
                c30 = vfmaq_laneq_f32::<3>(c30, b0, a2);
                c31 = vfmaq_laneq_f32::<3>(c31, b1, a2);
                c32 = vfmaq_laneq_f32::<3>(c32, b2, a2);
                c40 = vfmaq_laneq_f32::<0>(c40, b0, a3);
                c41 = vfmaq_laneq_f32::<0>(c41, b1, a3);
                c42 = vfmaq_laneq_f32::<0>(c42, b2, a3);
                c50 = vfmaq_laneq_f32::<1>(c50, b0, a3);
                c51 = vfmaq_laneq_f32::<1>(c51, b1, a3);
                c52 = vfmaq_laneq_f32::<1>(c52, b2, a3);
                c60 = vfmaq_laneq_f32::<2>(c60, b0, a3);
                c61 = vfmaq_laneq_f32::<2>(c61, b1, a3);
                c62 = vfmaq_laneq_f32::<2>(c62, b2, a3);
                c70 = vfmaq_laneq_f32::<3>(c70, b0, a3);
                c71 = vfmaq_laneq_f32::<3>(c71, b1, a3);
                c72 = vfmaq_laneq_f32::<3>(c72, b2, a3);

                a_ptr = a_ptr.add(16);
                b_ptr = bn.add(n_dim);
                k += 2;
            }
            if k < kc {
                let a0 = vld1q_f32(a_ptr);
                let a1 = vld1q_f32(a_ptr.add(4));
                let b0 = vld1q_f32(b_ptr);
                let b1 = vld1q_f32(b_ptr.add(4));
                let b2 = vld1q_f32(b_ptr.add(8));
                c00 = vfmaq_laneq_f32::<0>(c00, b0, a0);
                c01 = vfmaq_laneq_f32::<0>(c01, b1, a0);
                c02 = vfmaq_laneq_f32::<0>(c02, b2, a0);
                c10 = vfmaq_laneq_f32::<1>(c10, b0, a0);
                c11 = vfmaq_laneq_f32::<1>(c11, b1, a0);
                c12 = vfmaq_laneq_f32::<1>(c12, b2, a0);
                c20 = vfmaq_laneq_f32::<2>(c20, b0, a0);
                c21 = vfmaq_laneq_f32::<2>(c21, b1, a0);
                c22 = vfmaq_laneq_f32::<2>(c22, b2, a0);
                c30 = vfmaq_laneq_f32::<3>(c30, b0, a0);
                c31 = vfmaq_laneq_f32::<3>(c31, b1, a0);
                c32 = vfmaq_laneq_f32::<3>(c32, b2, a0);
                c40 = vfmaq_laneq_f32::<0>(c40, b0, a1);
                c41 = vfmaq_laneq_f32::<0>(c41, b1, a1);
                c42 = vfmaq_laneq_f32::<0>(c42, b2, a1);
                c50 = vfmaq_laneq_f32::<1>(c50, b0, a1);
                c51 = vfmaq_laneq_f32::<1>(c51, b1, a1);
                c52 = vfmaq_laneq_f32::<1>(c52, b2, a1);
                c60 = vfmaq_laneq_f32::<2>(c60, b0, a1);
                c61 = vfmaq_laneq_f32::<2>(c61, b1, a1);
                c62 = vfmaq_laneq_f32::<2>(c62, b2, a1);
                c70 = vfmaq_laneq_f32::<3>(c70, b0, a1);
                c71 = vfmaq_laneq_f32::<3>(c71, b1, a1);
                c72 = vfmaq_laneq_f32::<3>(c72, b2, a1);
            }
            let cp = c_panel.as_mut_ptr().add(j);
            let rows = [
                (c00, c01, c02),
                (c10, c11, c12),
                (c20, c21, c22),
                (c30, c31, c32),
                (c40, c41, c42),
                (c50, c51, c52),
                (c60, c61, c62),
                (c70, c71, c72),
            ];
            if is_last {
                for (r, (mut v0, mut v1, mut v2)) in rows.into_iter().enumerate() {
                    let bv = vdupq_n_f32(bias.map_or(0.0, |bs| bs[m0 + r]));
                    if let Some(rp) = res_panel {
                        let rptr = rp.as_ptr().add(r * n_dim + j);
                        v0 = vaddq_f32(v0, vld1q_f32(rptr));
                        v1 = vaddq_f32(v1, vld1q_f32(rptr.add(4)));
                        v2 = vaddq_f32(v2, vld1q_f32(rptr.add(8)));
                    }
                    let ch = m0 + r;
                    v0 = neon_apply_epilogue(v0, bv, zero, act, ch);
                    v1 = neon_apply_epilogue(v1, bv, zero, act, ch);
                    v2 = neon_apply_epilogue(v2, bv, zero, act, ch);
                    let dst = cp.add(r * n_dim);
                    vst1q_f32(dst, v0);
                    vst1q_f32(dst.add(4), v1);
                    vst1q_f32(dst.add(8), v2);
                }
            } else {
                for (r, (v0, v1, v2)) in rows.into_iter().enumerate() {
                    let dst = cp.add(r * n_dim);
                    vst1q_f32(dst, v0);
                    vst1q_f32(dst.add(4), v1);
                    vst1q_f32(dst.add(8), v2);
                }
            }
        } else {
            // Tail `mr in 1..8` still runs full 12-column NEON FMA (eliminates scalar YuNet heads!).
            let mut acc = [[zero; 3]; 8];
            if !is_first {
                for (r, acc_r) in acc.iter_mut().enumerate().take(mr) {
                    let cp = c_panel.as_ptr().add(r * n_dim + j);
                    acc_r[0] = vld1q_f32(cp);
                    acc_r[1] = vld1q_f32(cp.add(4));
                    acc_r[2] = vld1q_f32(cp.add(8));
                }
            }
            let mut a_ptr = ap.as_ptr();
            let mut b_ptr = b_base;
            for _ in 0..kc {
                let b0 = vld1q_f32(b_ptr);
                let b1 = vld1q_f32(b_ptr.add(4));
                let b2 = vld1q_f32(b_ptr.add(8));
                for (r, acc_r) in acc.iter_mut().enumerate().take(mr) {
                    let av = *a_ptr.add(r);
                    acc_r[0] = vfmaq_n_f32(acc_r[0], b0, av);
                    acc_r[1] = vfmaq_n_f32(acc_r[1], b1, av);
                    acc_r[2] = vfmaq_n_f32(acc_r[2], b2, av);
                }
                a_ptr = a_ptr.add(8);
                b_ptr = b_ptr.add(n_dim);
            }
            if is_last {
                for (r, acc_r) in acc.iter().enumerate().take(mr) {
                    let bv = vdupq_n_f32(bias.map_or(0.0, |bs| bs[m0 + r]));
                    let mut v0 = acc_r[0];
                    let mut v1 = acc_r[1];
                    let mut v2 = acc_r[2];
                    if let Some(rp) = res_panel {
                        let rptr = rp.as_ptr().add(r * n_dim + j);
                        v0 = vaddq_f32(v0, vld1q_f32(rptr));
                        v1 = vaddq_f32(v1, vld1q_f32(rptr.add(4)));
                        v2 = vaddq_f32(v2, vld1q_f32(rptr.add(8)));
                    }
                    let ch = m0 + r;
                    v0 = neon_apply_epilogue(v0, bv, zero, act, ch);
                    v1 = neon_apply_epilogue(v1, bv, zero, act, ch);
                    v2 = neon_apply_epilogue(v2, bv, zero, act, ch);
                    let dst = c_panel.as_mut_ptr().add(r * n_dim + j);
                    vst1q_f32(dst, v0);
                    vst1q_f32(dst.add(4), v1);
                    vst1q_f32(dst.add(8), v2);
                }
            } else {
                for (r, acc_r) in acc.iter().enumerate().take(mr) {
                    let dst = c_panel.as_mut_ptr().add(r * n_dim + j);
                    vst1q_f32(dst, acc_r[0]);
                    vst1q_f32(dst.add(4), acc_r[1]);
                    vst1q_f32(dst.add(8), acc_r[2]);
                }
            }
        }
        j_local += 12;
    }

    if j_local < nc {
        run_m_panel_scalar_direct(
            m0,
            mr,
            kc,
            j0 + j_local,
            nc - j_local,
            n_dim,
            ap,
            b_sub,
            bias,
            res_panel,
            act,
            is_first,
            is_last,
            c_panel,
        );
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn avx2_apply_epilogue(
    mut v: std::arch::x86_64::__m256,
    bias_v: std::arch::x86_64::__m256,
    zero: std::arch::x86_64::__m256,
    act: &FusedActivation,
    ch: usize,
) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    v = _mm256_add_ps(v, bias_v);
    match act {
        FusedActivation::None => v,
        FusedActivation::Relu => {
            let le = _mm256_cmp_ps::<_CMP_LE_OQ>(v, zero);
            _mm256_blendv_ps(v, zero, le)
        }
        FusedActivation::PReluChannel(slopes) => {
            let s = _mm256_set1_ps(slopes[ch]);
            let ge = _mm256_cmp_ps::<_CMP_GE_OQ>(v, zero);
            _mm256_blendv_ps(_mm256_mul_ps(v, s), v, ge)
        }
        FusedActivation::Clip { min, max } => {
            let min_v = _mm256_set1_ps(*min);
            let max_v = _mm256_set1_ps(*max);
            let lt = _mm256_cmp_ps::<_CMP_LT_OQ>(v, min_v);
            v = _mm256_blendv_ps(v, min_v, lt);
            let gt = _mm256_cmp_ps::<_CMP_GT_OQ>(v, max_v);
            _mm256_blendv_ps(v, max_v, gt)
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments, clippy::similar_names)]
#[target_feature(enable = "avx2,fma")]
unsafe fn run_m_panel_avx2_direct(
    m0: usize,
    mr: usize,
    kc: usize,
    j0: usize,
    nc: usize,
    n_dim: usize,
    ap: &[f32],
    b_sub: &[f32],
    bias: Option<&[f32]>,
    res_panel: Option<&[f32]>,
    act: &FusedActivation,
    is_first: bool,
    is_last: bool,
    c_panel: &mut [f32],
) {
    use std::arch::x86_64::*;
    let zero = _mm256_setzero_ps();
    let mut j_local = 0;
    while j_local + 16 <= nc {
        let j = j0 + j_local;
        let b_base = b_sub.as_ptr().add(j);
        let mut acc = [[zero; 2]; 6];
        if !is_first {
            for r in 0..mr {
                let cp = c_panel.as_ptr().add(r * n_dim + j);
                acc[r][0] = _mm256_loadu_ps(cp);
                acc[r][1] = _mm256_loadu_ps(cp.add(8));
            }
        }
        for k in 0..kc {
            let b0 = _mm256_loadu_ps(b_base.add(k * n_dim));
            let b1 = _mm256_loadu_ps(b_base.add(k * n_dim + 8));
            for r in 0..mr {
                let av = _mm256_set1_ps(*ap.as_ptr().add(k * 6 + r));
                acc[r][0] = _mm256_fmadd_ps(av, b0, acc[r][0]);
                acc[r][1] = _mm256_fmadd_ps(av, b1, acc[r][1]);
            }
        }
        for r in 0..mr {
            let dst = c_panel.as_mut_ptr().add(r * n_dim + j);
            if is_last {
                let bv = _mm256_set1_ps(bias.map_or(0.0, |bs| bs[m0 + r]));
                let mut v0 = acc[r][0];
                let mut v1 = acc[r][1];
                if let Some(rp) = res_panel {
                    let rptr = rp.as_ptr().add(r * n_dim + j);
                    v0 = _mm256_add_ps(v0, _mm256_loadu_ps(rptr));
                    v1 = _mm256_add_ps(v1, _mm256_loadu_ps(rptr.add(8)));
                }
                v0 = avx2_apply_epilogue(v0, bv, zero, act, m0 + r);
                v1 = avx2_apply_epilogue(v1, bv, zero, act, m0 + r);
                _mm256_storeu_ps(dst, v0);
                _mm256_storeu_ps(dst.add(8), v1);
            } else {
                _mm256_storeu_ps(dst, acc[r][0]);
                _mm256_storeu_ps(dst.add(8), acc[r][1]);
            }
        }
        j_local += 16;
    }
    if j_local < nc {
        run_m_panel_scalar_direct(
            m0,
            mr,
            kc,
            j0 + j_local,
            nc - j_local,
            n_dim,
            ap,
            b_sub,
            bias,
            res_panel,
            act,
            is_first,
            is_last,
            c_panel,
        );
    }
}

/// Direct `3x3 stride=2 group=1` convolution (zero `im2col`, zero `pack_b`, NEON `vld2q_f32`).
///
/// Parallelizes across `batch * c_out` planes in a single `moirai` dispatch.
#[allow(clippy::too_many_arguments)]
pub(super) fn conv3x3_s2_group1_fused(
    x: &[f32],
    w: &[f32],
    bias: Option<&[f32]>,
    residual: Option<&[f32]>,
    act: &FusedActivation,
    batch: usize,
    c_in: usize,
    c_out: usize,
    in_h: usize,
    in_w: usize,
    pt: usize,
    pl: usize,
    out_h: usize,
    out_w: usize,
    dst: &mut [f32],
    num_threads: usize,
) {
    let in_hw = in_h * in_w;
    let out_hw = out_h * out_w;
    let iy_start = pt.div_ceil(2).min(out_h);
    let iy_end = if in_h + pt >= 3 {
        ((in_h + pt - 3) / 2 + 1).min(out_h)
    } else {
        0
    };
    let ix_start = pl.div_ceil(2).min(out_w);
    let ix_end = if in_w + pl >= 3 {
        ((in_w + pl - 3) / 2 + 1).min(out_w)
    } else {
        0
    };

    let work_plane = |nc: usize, out_plane: &mut [f32]| {
        let n = nc / c_out;
        let oc = nc % c_out;
        let x_n = &x[n * c_in * in_hw..(n + 1) * c_in * in_hw];
        let w_oc = &w[oc * c_in * 9..(oc + 1) * c_in * 9];
        let bv = bias.map_or(0.0_f32, |bs| bs[oc]);
        let res_plane = residual.map(|r| &r[nc * out_hw..(nc + 1) * out_hw]);

        if c_in == 3 {
            // Single-pass RGB stem kernel: reads 3 input planes once, writes output once.
            let x0 = &x_n[0..in_hw];
            let x1 = &x_n[in_hw..2 * in_hw];
            let x2 = &x_n[2 * in_hw..3 * in_hw];
            let w0 = &w_oc[0..9];
            let w1 = &w_oc[9..18];
            let w2 = &w_oc[18..27];
            for oh in 0..out_h {
                let row_out = &mut out_plane[oh * out_w..(oh + 1) * out_w];
                let res_row = res_plane.map(|r| &r[oh * out_w..(oh + 1) * out_w]);
                if oh >= iy_start && oh < iy_end && ix_start < ix_end {
                    let iy0 = oh * 2 - pt;
                    let r00 = &x0[iy0 * in_w..];
                    let r01 = &x0[(iy0 + 1) * in_w..];
                    let r02 = &x0[(iy0 + 2) * in_w..];
                    let r10 = &x1[iy0 * in_w..];
                    let r11 = &x1[(iy0 + 1) * in_w..];
                    let r12 = &x1[(iy0 + 2) * in_w..];
                    let r20 = &x2[iy0 * in_w..];
                    let r21 = &x2[(iy0 + 1) * in_w..];
                    let r22 = &x2[(iy0 + 2) * in_w..];
                    for ow in 0..ix_start {
                        let mut acc = bv;
                        for kx in 0..3 {
                            let ix = (ow * 2 + kx) as isize - pl as isize;
                            if ix >= 0 && ix < in_w as isize {
                                let iu = ix as usize;
                                acc = r00[iu].mul_add(w0[kx], acc);
                                acc = r01[iu].mul_add(w0[3 + kx], acc);
                                acc = r02[iu].mul_add(w0[6 + kx], acc);
                                acc = r10[iu].mul_add(w1[kx], acc);
                                acc = r11[iu].mul_add(w1[3 + kx], acc);
                                acc = r12[iu].mul_add(w1[6 + kx], acc);
                                acc = r20[iu].mul_add(w2[kx], acc);
                                acc = r21[iu].mul_add(w2[3 + kx], acc);
                                acc = r22[iu].mul_add(w2[6 + kx], acc);
                            }
                        }
                        if let Some(rr) = res_row {
                            acc += rr[ow];
                        }
                        row_out[ow] = apply_act_scalar(acc, act, oc);
                    }
                    let interior_len = ix_end - ix_start;
                    let mut ox = 0usize;
                    #[cfg(target_arch = "aarch64")]
                    {
                        if interior_len >= 4 {
                            unsafe {
                                use std::arch::aarch64::*;
                                let bvec = vdupq_n_f32(bv);
                                let zero = vdupq_n_f32(0.0);
                                while ox + 4 <= interior_len
                                    && ((ix_start + ox) * 2 - pl) + 10 <= in_w
                                {
                                    let ix = (ix_start + ox) * 2 - pl;
                                    let mut acc = bvec;
                                    macro_rules! accum_ch {
                                        ($ra:ident, $rb:ident, $rc:ident, $wc:ident) => {
                                            let p0 = vld2q_f32($ra.as_ptr().add(ix));
                                            let p0r = vld2q_f32($ra.as_ptr().add(ix + 2));
                                            acc = vfmaq_n_f32(acc, p0.0, $wc[0]);
                                            acc = vfmaq_n_f32(acc, p0.1, $wc[1]);
                                            acc = vfmaq_n_f32(acc, p0r.0, $wc[2]);
                                            let p1 = vld2q_f32($rb.as_ptr().add(ix));
                                            let p1r = vld2q_f32($rb.as_ptr().add(ix + 2));
                                            acc = vfmaq_n_f32(acc, p1.0, $wc[3]);
                                            acc = vfmaq_n_f32(acc, p1.1, $wc[4]);
                                            acc = vfmaq_n_f32(acc, p1r.0, $wc[5]);
                                            let p2 = vld2q_f32($rc.as_ptr().add(ix));
                                            let p2r = vld2q_f32($rc.as_ptr().add(ix + 2));
                                            acc = vfmaq_n_f32(acc, p2.0, $wc[6]);
                                            acc = vfmaq_n_f32(acc, p2.1, $wc[7]);
                                            acc = vfmaq_n_f32(acc, p2r.0, $wc[8]);
                                        };
                                    }
                                    accum_ch!(r00, r01, r02, w0);
                                    accum_ch!(r10, r11, r12, w1);
                                    accum_ch!(r20, r21, r22, w2);
                                    if let Some(rr) = res_row {
                                        acc = vaddq_f32(
                                            acc,
                                            vld1q_f32(rr.as_ptr().add(ix_start + ox)),
                                        );
                                    }
                                    acc = neon_apply_epilogue(acc, zero, zero, act, oc);
                                    vst1q_f32(row_out.as_mut_ptr().add(ix_start + ox), acc);
                                    ox += 4;
                                }
                            }
                        }
                    }
                    while ox < interior_len {
                        let ow = ix_start + ox;
                        let ix = ow * 2 - pl;
                        let mut acc = bv;
                        for (ra, rb, rc, wc) in [
                            (r00, r01, r02, w0),
                            (r10, r11, r12, w1),
                            (r20, r21, r22, w2),
                        ] {
                            acc = ra[ix].mul_add(wc[0], acc);
                            acc = ra[ix + 1].mul_add(wc[1], acc);
                            acc = ra[ix + 2].mul_add(wc[2], acc);
                            acc = rb[ix].mul_add(wc[3], acc);
                            acc = rb[ix + 1].mul_add(wc[4], acc);
                            acc = rb[ix + 2].mul_add(wc[5], acc);
                            acc = rc[ix].mul_add(wc[6], acc);
                            acc = rc[ix + 1].mul_add(wc[7], acc);
                            acc = rc[ix + 2].mul_add(wc[8], acc);
                        }
                        if let Some(rr) = res_row {
                            acc += rr[ow];
                        }
                        row_out[ow] = apply_act_scalar(acc, act, oc);
                        ox += 1;
                    }
                    for ow in ix_end..out_w {
                        let mut acc = bv;
                        for kx in 0..3 {
                            let ix = (ow * 2 + kx) as isize - pl as isize;
                            if ix >= 0 && ix < in_w as isize {
                                let iu = ix as usize;
                                acc = r00[iu].mul_add(w0[kx], acc);
                                acc = r01[iu].mul_add(w0[3 + kx], acc);
                                acc = r02[iu].mul_add(w0[6 + kx], acc);
                                acc = r10[iu].mul_add(w1[kx], acc);
                                acc = r11[iu].mul_add(w1[3 + kx], acc);
                                acc = r12[iu].mul_add(w1[6 + kx], acc);
                                acc = r20[iu].mul_add(w2[kx], acc);
                                acc = r21[iu].mul_add(w2[3 + kx], acc);
                                acc = r22[iu].mul_add(w2[6 + kx], acc);
                            }
                        }
                        if let Some(rr) = res_row {
                            acc += rr[ow];
                        }
                        row_out[ow] = apply_act_scalar(acc, act, oc);
                    }
                } else {
                    for ow in 0..out_w {
                        let mut acc = bv;
                        for ky in 0..3 {
                            let iy = (oh * 2 + ky) as isize - pt as isize;
                            if iy < 0 || iy >= in_h as isize {
                                continue;
                            }
                            let iyu = iy as usize * in_w;
                            for kx in 0..3 {
                                let ix = (ow * 2 + kx) as isize - pl as isize;
                                if ix >= 0 && ix < in_w as isize {
                                    let idx = iyu + ix as usize;
                                    let k = ky * 3 + kx;
                                    acc = x0[idx].mul_add(w0[k], acc);
                                    acc = x1[idx].mul_add(w1[k], acc);
                                    acc = x2[idx].mul_add(w2[k], acc);
                                }
                            }
                        }
                        if let Some(rr) = res_row {
                            acc += rr[ow];
                        }
                        row_out[ow] = apply_act_scalar(acc, act, oc);
                    }
                }
            }
            return;
        }

        // General `c_in` direct 3x3 s=2 loop.
        out_plane.fill(bv);
        for ic in 0..c_in {
            let in_plane = &x_n[ic * in_hw..(ic + 1) * in_hw];
            let wc = &w_oc[ic * 9..(ic + 1) * 9];
            for oh in 0..out_h {
                let row_out = &mut out_plane[oh * out_w..(oh + 1) * out_w];
                for (ow, slot) in row_out.iter_mut().enumerate() {
                    let mut acc = *slot;
                    for ky in 0..3 {
                        let iy = (oh * 2 + ky) as isize - pt as isize;
                        if iy < 0 || iy >= in_h as isize {
                            continue;
                        }
                        let iyu = iy as usize * in_w;
                        for kx in 0..3 {
                            let ix = (ow * 2 + kx) as isize - pl as isize;
                            if ix >= 0 && ix < in_w as isize {
                                acc = in_plane[iyu + ix as usize].mul_add(wc[ky * 3 + kx], acc);
                            }
                        }
                    }
                    *slot = acc;
                }
            }
        }
        if let Some(rp) = res_plane {
            for (d, &rv) in out_plane.iter_mut().zip(rp) {
                *d = apply_act_scalar(*d + rv, act, oc);
            }
        } else if !matches!(act, FusedActivation::None) {
            for d in out_plane.iter_mut() {
                *d = apply_act_scalar(*d, act, oc);
            }
        }
    };

    if num_threads > 1 && batch * c_out >= 4 && batch * c_out * out_hw >= 16_384 {
        moirai::for_each_chunk_mut_enumerated_with::<moirai::AdaptiveWithThreshold<1>, _, _>(
            dst, out_hw, work_plane,
        );
    } else {
        for (nc, out_plane) in dst.chunks_exact_mut(out_hw).enumerate() {
            work_plane(nc, out_plane);
        }
    }
}

/// Workspace-reusing `im2col` for 2-D `group == 1` NCHW convolutions.
#[allow(clippy::too_many_arguments)]
pub(super) fn im2col_2d_nchw(
    x_n: &[f32],
    c_in: usize,
    in_h: usize,
    in_w: usize,
    kh: usize,
    kw: usize,
    sh: usize,
    sw: usize,
    dh: usize,
    dw: usize,
    pt: usize,
    pl: usize,
    pb: usize,
    pr: usize,
    out_h: usize,
    out_w: usize,
    col: &mut [f32],
    num_threads: usize,
) {
    let in_hw = in_h * in_w;
    let out_hw = out_h * out_w;
    let k_hw = kh * kw;
    let has_pad = pt != 0 || pl != 0 || pb != 0 || pr != 0;
    let total = c_in * k_hw * out_hw;

    if num_threads > 1 && c_in >= 4 && total >= 131_072 {
        let chunk_len = k_hw * out_hw;
        moirai::for_each_chunk_mut_enumerated_with::<moirai::AdaptiveWithThreshold<1>, _, _>(
            col,
            chunk_len,
            |ic, col_c| {
                if has_pad {
                    col_c.fill(0.0);
                }
                let in_plane = &x_n[ic * in_hw..(ic + 1) * in_hw];
                im2col_one_channel(
                    in_plane, in_h, in_w, kh, kw, sh, sw, dh, dw, pt, pl, out_h, out_w, col_c,
                );
            },
        );
        return;
    }

    if has_pad {
        col.fill(0.0);
    }
    for ic in 0..c_in {
        let in_plane = &x_n[ic * in_hw..(ic + 1) * in_hw];
        let col_c = &mut col[ic * k_hw * out_hw..(ic + 1) * k_hw * out_hw];
        im2col_one_channel(
            in_plane, in_h, in_w, kh, kw, sh, sw, dh, dw, pt, pl, out_h, out_w, col_c,
        );
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn im2col_one_channel(
    in_plane: &[f32],
    in_h: usize,
    in_w: usize,
    kh: usize,
    kw: usize,
    sh: usize,
    sw: usize,
    dh: usize,
    dw: usize,
    pt: usize,
    pl: usize,
    out_h: usize,
    out_w: usize,
    col_c: &mut [f32],
) {
    let out_hw = out_h * out_w;
    for ky in 0..kh {
        let ky_d = ky * dh;
        for kx in 0..kw {
            let kx_d = kx * dw;
            let col_k_base = (ky * kw + kx) * out_hw;
            if sw == 1 {
                let ow_start = pl.saturating_sub(kx_d).min(out_w);
                let ow_end = (in_w + pl).saturating_sub(kx_d).min(out_w);
                if ow_start >= ow_end {
                    continue;
                }
                let ix_start = ow_start + kx_d - pl;
                let len = ow_end - ow_start;
                for oh in 0..out_h {
                    let iy = (oh * sh + ky_d) as isize - pt as isize;
                    if iy >= 0 && iy < in_h as isize {
                        let in_off = iy as usize * in_w + ix_start;
                        let col_off = col_k_base + oh * out_w + ow_start;
                        col_c[col_off..col_off + len]
                            .copy_from_slice(&in_plane[in_off..in_off + len]);
                    }
                }
            } else {
                let ow_start = pl.saturating_sub(kx_d).div_ceil(sw).min(out_w);
                let ix_limit = (in_w + pl).saturating_sub(kx_d);
                let ow_end = if ix_limit == 0 {
                    0
                } else {
                    ix_limit.div_ceil(sw).min(out_w)
                };
                if ow_start >= ow_end {
                    continue;
                }
                for oh in 0..out_h {
                    let iy = (oh * sh + ky_d) as isize - pt as isize;
                    if iy >= 0 && iy < in_h as isize {
                        let in_row = &in_plane[iy as usize * in_w..];
                        let col_row = &mut col_c[col_k_base + oh * out_w..];
                        for ow in ow_start..ow_end {
                            col_row[ow] = in_row[ow * sw + kx_d - pl];
                        }
                    }
                }
            }
        }
    }
}

/// Fused depthwise `3x3` convolution (`group == c_in`, `dh == dw == 1`, `sh == sw in {1, 2}`).
#[allow(clippy::too_many_arguments)]
pub(super) fn dwconv3x3_fused(
    x: &[f32],
    w: &[f32],
    bias: Option<&[f32]>,
    residual: Option<&[f32]>,
    act: &FusedActivation,
    batch: usize,
    c: usize,
    in_h: usize,
    in_w: usize,
    stride: usize,
    pt: usize,
    pl: usize,
    out_h: usize,
    out_w: usize,
    dst: &mut [f32],
    num_threads: usize,
) {
    let in_hw = in_h * in_w;
    let out_hw = out_h * out_w;
    let planes = batch * c;
    let parallel = num_threads > 1 && planes >= 8 && planes * out_hw >= 32_768;

    let work_plane = |nc: usize, out_plane: &mut [f32]| {
        let ch = nc % c;
        let in_plane = &x[nc * in_hw..(nc + 1) * in_hw];
        let wk: [f32; 9] = [
            w[ch * 9],
            w[ch * 9 + 1],
            w[ch * 9 + 2],
            w[ch * 9 + 3],
            w[ch * 9 + 4],
            w[ch * 9 + 5],
            w[ch * 9 + 6],
            w[ch * 9 + 7],
            w[ch * 9 + 8],
        ];
        let bv = bias.map_or(0.0_f32, |bs| bs[ch]);
        let res_plane = residual.map(|r| &r[nc * out_hw..(nc + 1) * out_hw]);
        if stride == 1 {
            dwconv3x3_s1_plane(
                in_plane, in_h, in_w, &wk, bv, res_plane, act, ch, pt, pl, out_h, out_w, out_plane,
            );
        } else {
            dwconv3x3_s2_plane(
                in_plane, in_h, in_w, &wk, bv, res_plane, act, ch, pt, pl, out_h, out_w, out_plane,
            );
        }
    };

    if parallel {
        moirai::for_each_chunk_mut_enumerated_with::<moirai::AdaptiveWithThreshold<1>, _, _>(
            dst, out_hw, work_plane,
        );
    } else {
        for (nc, out_plane) in dst.chunks_exact_mut(out_hw).enumerate() {
            work_plane(nc, out_plane);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn dwconv3x3_s1_plane(
    in_plane: &[f32],
    in_h: usize,
    in_w: usize,
    wk: &[f32; 9],
    bv: f32,
    res_plane: Option<&[f32]>,
    act: &FusedActivation,
    ch: usize,
    pt: usize,
    pl: usize,
    out_h: usize,
    out_w: usize,
    out_plane: &mut [f32],
) {
    let iy_start = pt.min(out_h);
    let iy_end = if in_h + pt >= 3 {
        (in_h + pt - 2).min(out_h)
    } else {
        0
    };
    let ix_start = pl.min(out_w);
    let ix_end = if in_w + pl >= 3 {
        (in_w + pl - 2).min(out_w)
    } else {
        0
    };

    for oh in 0..out_h {
        let row_out = &mut out_plane[oh * out_w..(oh + 1) * out_w];
        let res_row = res_plane.map(|r| &r[oh * out_w..(oh + 1) * out_w]);
        if oh >= iy_start && oh < iy_end && ix_start < ix_end {
            let r0 = &in_plane[(oh - pt) * in_w..];
            let r1 = &in_plane[(oh - pt + 1) * in_w..];
            let r2 = &in_plane[(oh - pt + 2) * in_w..];

            for ow in 0..ix_start {
                let mut acc = bv;
                for kx in 0..3 {
                    let ix = (ow + kx) as isize - pl as isize;
                    if ix >= 0 && ix < in_w as isize {
                        let iu = ix as usize;
                        acc = r0[iu].mul_add(wk[kx], acc);
                        acc = r1[iu].mul_add(wk[3 + kx], acc);
                        acc = r2[iu].mul_add(wk[6 + kx], acc);
                    }
                }
                if let Some(rr) = res_row {
                    acc += rr[ow];
                }
                row_out[ow] = apply_act_scalar(acc, act, ch);
            }

            let in_x0 = ix_start - pl;
            let interior_len = ix_end - ix_start;
            let mut ox = 0usize;
            #[cfg(target_arch = "aarch64")]
            {
                if interior_len >= 4 {
                    // Sliding-window `vextq_f32`: 2 loads per row instead of 3 (33% fewer L1D loads).
                    unsafe {
                        use std::arch::aarch64::*;
                        let bvec = vdupq_n_f32(bv);
                        let zero = vdupq_n_f32(0.0);
                        let w00 = wk[0];
                        let w01 = wk[1];
                        let w02 = wk[2];
                        let w10 = wk[3];
                        let w11 = wk[4];
                        let w12 = wk[5];
                        let w20 = wk[6];
                        let w21 = wk[7];
                        let w22 = wk[8];
                        while ox + 4 <= interior_len && in_x0 + ox + 8 <= in_w {
                            let ix = in_x0 + ox;
                            let mut acc = bvec;
                            let a0 = vld1q_f32(r0.as_ptr().add(ix));
                            let a1 = vld1q_f32(r0.as_ptr().add(ix + 4));
                            acc = vfmaq_n_f32(acc, a0, w00);
                            acc = vfmaq_n_f32(acc, vextq_f32::<1>(a0, a1), w01);
                            acc = vfmaq_n_f32(acc, vextq_f32::<2>(a0, a1), w02);
                            let b0 = vld1q_f32(r1.as_ptr().add(ix));
                            let b1 = vld1q_f32(r1.as_ptr().add(ix + 4));
                            acc = vfmaq_n_f32(acc, b0, w10);
                            acc = vfmaq_n_f32(acc, vextq_f32::<1>(b0, b1), w11);
                            acc = vfmaq_n_f32(acc, vextq_f32::<2>(b0, b1), w12);
                            let c0 = vld1q_f32(r2.as_ptr().add(ix));
                            let c1 = vld1q_f32(r2.as_ptr().add(ix + 4));
                            acc = vfmaq_n_f32(acc, c0, w20);
                            acc = vfmaq_n_f32(acc, vextq_f32::<1>(c0, c1), w21);
                            acc = vfmaq_n_f32(acc, vextq_f32::<2>(c0, c1), w22);
                            if let Some(rr) = res_row {
                                acc = vaddq_f32(acc, vld1q_f32(rr.as_ptr().add(ix_start + ox)));
                            }
                            acc = neon_apply_epilogue(acc, zero, zero, act, ch);
                            vst1q_f32(row_out.as_mut_ptr().add(ix_start + ox), acc);
                            ox += 4;
                        }
                    }
                }
            }
            while ox < interior_len {
                let ix = in_x0 + ox;
                let mut acc = bv;
                acc = r0[ix].mul_add(wk[0], acc);
                acc = r0[ix + 1].mul_add(wk[1], acc);
                acc = r0[ix + 2].mul_add(wk[2], acc);
                acc = r1[ix].mul_add(wk[3], acc);
                acc = r1[ix + 1].mul_add(wk[4], acc);
                acc = r1[ix + 2].mul_add(wk[5], acc);
                acc = r2[ix].mul_add(wk[6], acc);
                acc = r2[ix + 1].mul_add(wk[7], acc);
                acc = r2[ix + 2].mul_add(wk[8], acc);
                if let Some(rr) = res_row {
                    acc += rr[ix_start + ox];
                }
                row_out[ix_start + ox] = apply_act_scalar(acc, act, ch);
                ox += 1;
            }

            for ow in ix_end..out_w {
                let mut acc = bv;
                for kx in 0..3 {
                    let ix = (ow + kx) as isize - pl as isize;
                    if ix >= 0 && ix < in_w as isize {
                        let iu = ix as usize;
                        acc = r0[iu].mul_add(wk[kx], acc);
                        acc = r1[iu].mul_add(wk[3 + kx], acc);
                        acc = r2[iu].mul_add(wk[6 + kx], acc);
                    }
                }
                if let Some(rr) = res_row {
                    acc += rr[ow];
                }
                row_out[ow] = apply_act_scalar(acc, act, ch);
            }
        } else {
            for ow in 0..out_w {
                let mut acc = bv;
                for ky in 0..3 {
                    let iy = (oh + ky) as isize - pt as isize;
                    if iy < 0 || iy >= in_h as isize {
                        continue;
                    }
                    let in_row = &in_plane[iy as usize * in_w..];
                    for kx in 0..3 {
                        let ix = (ow + kx) as isize - pl as isize;
                        if ix >= 0 && ix < in_w as isize {
                            acc = in_row[ix as usize].mul_add(wk[ky * 3 + kx], acc);
                        }
                    }
                }
                if let Some(rr) = res_row {
                    acc += rr[ow];
                }
                row_out[ow] = apply_act_scalar(acc, act, ch);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn dwconv3x3_s2_plane(
    in_plane: &[f32],
    in_h: usize,
    in_w: usize,
    wk: &[f32; 9],
    bv: f32,
    res_plane: Option<&[f32]>,
    act: &FusedActivation,
    ch: usize,
    pt: usize,
    pl: usize,
    out_h: usize,
    out_w: usize,
    out_plane: &mut [f32],
) {
    let iy_start = pt.div_ceil(2).min(out_h);
    let iy_end = if in_h + pt >= 3 {
        ((in_h + pt - 3) / 2 + 1).min(out_h)
    } else {
        0
    };
    let ix_start = pl.div_ceil(2).min(out_w);
    let ix_end = if in_w + pl >= 3 {
        ((in_w + pl - 3) / 2 + 1).min(out_w)
    } else {
        0
    };

    for oh in 0..out_h {
        let row_out = &mut out_plane[oh * out_w..(oh + 1) * out_w];
        let res_row = res_plane.map(|r| &r[oh * out_w..(oh + 1) * out_w]);
        if oh >= iy_start && oh < iy_end && ix_start < ix_end {
            let iy0 = oh * 2 - pt;
            let r0 = &in_plane[iy0 * in_w..];
            let r1 = &in_plane[(iy0 + 1) * in_w..];
            let r2 = &in_plane[(iy0 + 2) * in_w..];
            for ow in 0..ix_start {
                let mut acc = bv;
                for kx in 0..3 {
                    let ix = (ow * 2 + kx) as isize - pl as isize;
                    if ix >= 0 && ix < in_w as isize {
                        let iu = ix as usize;
                        acc = r0[iu].mul_add(wk[kx], acc);
                        acc = r1[iu].mul_add(wk[3 + kx], acc);
                        acc = r2[iu].mul_add(wk[6 + kx], acc);
                    }
                }
                if let Some(rr) = res_row {
                    acc += rr[ow];
                }
                row_out[ow] = apply_act_scalar(acc, act, ch);
            }
            let interior_len = ix_end - ix_start;
            let mut ox = 0usize;
            #[cfg(target_arch = "aarch64")]
            {
                if interior_len >= 4 {
                    unsafe {
                        use std::arch::aarch64::*;
                        let bvec = vdupq_n_f32(bv);
                        let zero = vdupq_n_f32(0.0);
                        let w00 = wk[0];
                        let w01 = wk[1];
                        let w02 = wk[2];
                        let w10 = wk[3];
                        let w11 = wk[4];
                        let w12 = wk[5];
                        let w20 = wk[6];
                        let w21 = wk[7];
                        let w22 = wk[8];
                        while ox + 4 <= interior_len && ((ix_start + ox) * 2 - pl) + 10 <= in_w {
                            let ix = (ix_start + ox) * 2 - pl;
                            let mut acc = bvec;
                            let p0 = vld2q_f32(r0.as_ptr().add(ix));
                            let p0_r = vld2q_f32(r0.as_ptr().add(ix + 2));
                            acc = vfmaq_n_f32(acc, p0.0, w00);
                            acc = vfmaq_n_f32(acc, p0.1, w01);
                            acc = vfmaq_n_f32(acc, p0_r.0, w02);
                            let p1 = vld2q_f32(r1.as_ptr().add(ix));
                            let p1_r = vld2q_f32(r1.as_ptr().add(ix + 2));
                            acc = vfmaq_n_f32(acc, p1.0, w10);
                            acc = vfmaq_n_f32(acc, p1.1, w11);
                            acc = vfmaq_n_f32(acc, p1_r.0, w12);
                            let p2 = vld2q_f32(r2.as_ptr().add(ix));
                            let p2_r = vld2q_f32(r2.as_ptr().add(ix + 2));
                            acc = vfmaq_n_f32(acc, p2.0, w20);
                            acc = vfmaq_n_f32(acc, p2.1, w21);
                            acc = vfmaq_n_f32(acc, p2_r.0, w22);
                            if let Some(rr) = res_row {
                                acc = vaddq_f32(acc, vld1q_f32(rr.as_ptr().add(ix_start + ox)));
                            }
                            acc = neon_apply_epilogue(acc, zero, zero, act, ch);
                            vst1q_f32(row_out.as_mut_ptr().add(ix_start + ox), acc);
                            ox += 4;
                        }
                    }
                }
            }
            while ox < interior_len {
                let ow = ix_start + ox;
                let ix = ow * 2 - pl;
                let mut acc = bv;
                acc = r0[ix].mul_add(wk[0], acc);
                acc = r0[ix + 1].mul_add(wk[1], acc);
                acc = r0[ix + 2].mul_add(wk[2], acc);
                acc = r1[ix].mul_add(wk[3], acc);
                acc = r1[ix + 1].mul_add(wk[4], acc);
                acc = r1[ix + 2].mul_add(wk[5], acc);
                acc = r2[ix].mul_add(wk[6], acc);
                acc = r2[ix + 1].mul_add(wk[7], acc);
                acc = r2[ix + 2].mul_add(wk[8], acc);
                if let Some(rr) = res_row {
                    acc += rr[ow];
                }
                row_out[ow] = apply_act_scalar(acc, act, ch);
                ox += 1;
            }
            for ow in ix_end..out_w {
                let mut acc = bv;
                for kx in 0..3 {
                    let ix = (ow * 2 + kx) as isize - pl as isize;
                    if ix >= 0 && ix < in_w as isize {
                        let iu = ix as usize;
                        acc = r0[iu].mul_add(wk[kx], acc);
                        acc = r1[iu].mul_add(wk[3 + kx], acc);
                        acc = r2[iu].mul_add(wk[6 + kx], acc);
                    }
                }
                if let Some(rr) = res_row {
                    acc += rr[ow];
                }
                row_out[ow] = apply_act_scalar(acc, act, ch);
            }
        } else {
            for ow in 0..out_w {
                let mut acc = bv;
                for ky in 0..3 {
                    let iy = (oh * 2 + ky) as isize - pt as isize;
                    if iy < 0 || iy >= in_h as isize {
                        continue;
                    }
                    let in_row = &in_plane[iy as usize * in_w..];
                    for kx in 0..3 {
                        let ix = (ow * 2 + kx) as isize - pl as isize;
                        if ix >= 0 && ix < in_w as isize {
                            acc = in_row[ix as usize].mul_add(wk[ky * 3 + kx], acc);
                        }
                    }
                }
                if let Some(rr) = res_row {
                    acc += rr[ow];
                }
                row_out[ow] = apply_act_scalar(acc, act, ch);
            }
        }
    }
}

/// Fast `MaxPool 2x2 stride 2 pad 0` with AArch64 NEON `vld2q_f32` + `vmaxq_f32`.
#[allow(clippy::too_many_arguments)]
pub(super) fn max_pool2x2_s2(
    src: &[f32],
    batch: usize,
    channels: usize,
    in_h: usize,
    in_w: usize,
    out_h: usize,
    out_w: usize,
    dst: &mut [f32],
    num_threads: usize,
) {
    let in_hw = in_h * in_w;
    let out_hw = out_h * out_w;
    let iy_end = (in_h / 2).min(out_h);
    let ix_end = (in_w / 2).min(out_w);
    let work = |nc: usize, out_plane: &mut [f32]| {
        let in_plane = &src[nc * in_hw..(nc + 1) * in_hw];
        for oh in 0..iy_end {
            let r0 = &in_plane[(oh * 2) * in_w..];
            let r1 = &in_plane[(oh * 2 + 1) * in_w..];
            let row_out = &mut out_plane[oh * out_w..(oh + 1) * out_w];
            let mut ow = 0usize;
            #[cfg(target_arch = "aarch64")]
            {
                if ix_end >= 4 {
                    unsafe {
                        use std::arch::aarch64::*;
                        while ow + 4 <= ix_end {
                            let a = vld2q_f32(r0.as_ptr().add(ow * 2));
                            let b = vld2q_f32(r1.as_ptr().add(ow * 2));
                            let m = vmaxq_f32(vmaxq_f32(a.0, a.1), vmaxq_f32(b.0, b.1));
                            vst1q_f32(row_out.as_mut_ptr().add(ow), m);
                            ow += 4;
                        }
                    }
                }
            }
            while ow < ix_end {
                let ix = ow * 2;
                row_out[ow] = r0[ix].max(r0[ix + 1]).max(r1[ix].max(r1[ix + 1]));
                ow += 1;
            }
            for (ow_tail, slot) in row_out.iter_mut().enumerate().skip(ix_end) {
                let ix = ow_tail * 2;
                let mut best = f32::NEG_INFINITY;
                if ix < in_w {
                    best = best.max(r0[ix]).max(r1[ix]);
                }
                if ix + 1 < in_w {
                    best = best.max(r0[ix + 1]).max(r1[ix + 1]);
                }
                *slot = best;
            }
        }
        for oh in iy_end..out_h {
            let row_out = &mut out_plane[oh * out_w..(oh + 1) * out_w];
            let iy0 = oh * 2;
            let iy1 = iy0 + 1;
            for (ow, slot) in row_out.iter_mut().enumerate() {
                let ix = ow * 2;
                let mut best = f32::NEG_INFINITY;
                if iy0 < in_h {
                    let r0 = &in_plane[iy0 * in_w..];
                    if ix < in_w {
                        best = best.max(r0[ix]);
                    }
                    if ix + 1 < in_w {
                        best = best.max(r0[ix + 1]);
                    }
                }
                if iy1 < in_h {
                    let r1 = &in_plane[iy1 * in_w..];
                    if ix < in_w {
                        best = best.max(r1[ix]);
                    }
                    if ix + 1 < in_w {
                        best = best.max(r1[ix + 1]);
                    }
                }
                *slot = best;
            }
        }
    };
    if num_threads > 1 && batch * channels >= 8 && batch * channels * out_hw >= 32_768 {
        moirai::for_each_chunk_mut_enumerated_with::<moirai::AdaptiveWithThreshold<1>, _, _>(
            dst, out_hw, work,
        );
    } else {
        for (nc, out_plane) in dst.chunks_exact_mut(out_hw).enumerate() {
            work(nc, out_plane);
        }
    }
}

/// Fast 4-D `NCHW -> NHWC` (`perm = [0, 2, 3, 1]`) direct transpose.
pub(super) fn transpose_nchw_to_nhwc(
    src: &[f32],
    batch: usize,
    channels: usize,
    h: usize,
    w: usize,
    dst: &mut [f32],
) {
    let hw = h * w;
    let chw = channels * hw;
    for n in 0..batch {
        let s_n = &src[n * chw..(n + 1) * chw];
        let d_n = &mut dst[n * chw..(n + 1) * chw];
        for c in 0..channels {
            let s_c = &s_n[c * hw..(c + 1) * hw];
            for (p, &v) in s_c.iter().enumerate() {
                d_n[p * channels + c] = v;
            }
        }
    }
}

/// Fast single-thread elementwise binary op on same-shape contiguous `f32` slices.
#[inline]
pub(super) fn binary_same_shape(op: &str, a: &[f32], b: &[f32], out: &mut [f32]) {
    match op {
        "Add" => {
            for ((d, &x), &y) in out.iter_mut().zip(a).zip(b) {
                *d = x + y;
            }
        }
        "Sub" => {
            for ((d, &x), &y) in out.iter_mut().zip(a).zip(b) {
                *d = x - y;
            }
        }
        "Mul" => {
            for ((d, &x), &y) in out.iter_mut().zip(a).zip(b) {
                *d = x * y;
            }
        }
        "Div" => {
            for ((d, &x), &y) in out.iter_mut().zip(a).zip(b) {
                *d = x / y;
            }
        }
        _ => unreachable!(),
    }
}
