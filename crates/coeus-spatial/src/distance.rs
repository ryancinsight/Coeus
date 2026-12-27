//! Meijster–Roerdink–Hesselink (2000) core EDT routines.
//!
//! Adapted from RITK's exact physical EDT (ryancinsight/ritk, d1e2064).
use crate::{Grid3, KernelError};

/// Index differences are exact for addressable image rows up to 2^53.
/// Form the physical displacement before squaring, so even a spacing
/// whose square overflows contributes zero at its own site.
#[inline]
fn squared_offset(x: usize, site: usize, spacing: f64) -> f64 {
    let d = x.abs_diff(site) as f64 * spacing;
    d * d
}

/// The nearest seed on each side is sufficient. Convert its integer
/// distance once, avoiding accumulated rounding of repeated spacing steps.
fn phase1_row(foreground: &[bool], target: bool, spacing: f64, out: &mut [f64]) {
    let mut left = None;
    for (x, &seed) in foreground.iter().enumerate() {
        if seed == target {
            left = Some(x);
        }
        out[x] = left.map_or(f64::INFINITY, |i| squared_offset(x, i, spacing));
    }
    let mut right = None;
    for (x, &seed) in foreground.iter().enumerate().rev() {
        if seed == target {
            right = Some(x);
        } else if let Some(i) = right {
            out[x] = out[x].min(squared_offset(x, i, spacing));
        }
    }
}

struct Segment {
    site: usize,
    start: usize,
}

/// For i < u, the cost at i minus the cost at u increases linearly
/// with slope 2(u−i)s². Its unique root is
/// `(i+u)/2 + (g[u]−g[i])/(2(u−i)s²)`. Equal heights give an exact
/// integer bisector test. For extreme scales, use staged division
/// if the slope would lose its normal representation.
///
/// At the nearest integer sample k the first strict win is k or k+1.
/// Compare the actual costs there: rounding the root to an integer
/// alone cannot distinguish opposite sides of a storage rounding tie.
/// Saturation projects out-of-row roots onto the nearest endpoint,
/// including ±∞ when the spacing is smaller than a normal number.
#[inline]
fn first_win(i: usize, u: usize, costs: &[f64], spacing: f64) -> usize {
    let gap = u - i;
    let delta = costs[u] - costs[i];
    if delta == 0.0 {
        return i + gap / 2 + 1;
    }
    let span = 2.0 * gap as f64;
    let slope = span * spacing * spacing;
    let shift = if slope.is_normal() {
        delta / slope
    } else {
        (delta / spacing) / span / spacing
    };
    let root = (i as f64 + u as f64) * 0.5 + shift;
    let sample = (root.round() as usize).min(costs.len() - 1);
    let earlier = squared_offset(sample, i, spacing) + costs[i];
    let later = squared_offset(sample, u, spacing) + costs[u];
    sample + usize::from(earlier <= later)
}

/// Keep strictly increasing first winning samples. If the new site
/// overtakes the last one by its start, the last site has no interval
/// left. Use the same discrete boundary to pop and to insert, so a
/// duplicate start cannot hide a previous minimum. Each site is pushed
/// and popped at most once. The output intervals partition the row.
fn meijster_row(costs: &[f64], spacing: f64, envelope: &mut Vec<Segment>, out: &mut [f64]) {
    if costs.len() == 1 {
        out[0] = costs[0];
        return;
    }
    envelope.clear();
    for (site, cost) in costs.iter().enumerate() {
        if !cost.is_finite() {
            continue;
        }
        let start = loop {
            let Some(last) = envelope.last() else {
                break 0;
            };
            let x = first_win(last.site, site, costs, spacing);
            if x > last.start {
                break x;
            }
            envelope.pop();
        };
        if start < costs.len() {
            envelope.push(Segment { site, start });
        }
    }
    if envelope.is_empty() {
        out.fill(f64::INFINITY);
        return;
    }
    let mut end = out.len();
    for segment in envelope.iter().rev() {
        let site = segment.site;
        for (x, value) in (segment.start..end).zip(&mut out[segment.start..end]) {
            *value = squared_offset(x, site, spacing) + costs[site];
        }
        end = segment.start;
    }
}

/// Output convention. Unsigned transforms use true samples as sites.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Measure {
    /// Physical distance to a true voxel centre.
    Euclidean,
    /// Squared physical distance, with only one final f32 rounding.
    Squared,
    /// Distance to the nearest opposite class centre, negative inside.
    Signed,
}

/// Exact separable transform, with f64 envelope calculations and f32 output.
/// An absent target class has infinite distance. For signed all-true data
/// the result is negative infinity. The two signs share both work buffers.
pub fn distance_map(fg: &[bool], grid: Grid3, measure: Measure) -> Result<Vec<f32>, KernelError> {
    grid.check(fg.len())?;
    let mut output = vec![0.0; fg.len()];
    let mut first = vec![0.0; fg.len()];
    let mut second = vec![0.0; fg.len()];
    let mut run = |target| {
        transform(
            fg,
            grid,
            measure,
            target,
            &mut first,
            &mut second,
            &mut output,
        )
    };
    run(true);
    if measure == Measure::Signed {
        run(false);
    }
    Ok(output)
}

fn transform(
    fg: &[bool],
    grid: Grid3,
    measure: Measure,
    target: bool,
    g1: &mut [f64],
    g2: &mut [f64],
    result: &mut [f32],
) {
    let [nz, ny, nx] = grid.dims;
    let [sz, sy, sx] = grid.spacing;
    // Phase 1: 1-D DT along X for each (iz, iy) row — parallel over rows.
    //
    // Each (iz, iy) row is an independent nx-element contiguous chunk of g1:
    // chunk_idx = iz * ny + iy, so iz = chunk_idx / ny, iy = chunk_idx % ny.
    //
    // Safety: `fg` is `&[bool]` (Sync); each closure writes to a disjoint
    // nx-element chunk of g1 — no aliasing across threads.

    moirai::for_each_chunk_mut_enumerated_with::<moirai::Adaptive, _, _>(
        g1,
        nx,
        |chunk_idx, out_chunk| {
            let iz = chunk_idx / ny;
            let iy = chunk_idx % ny;
            let base = iz * ny * nx + iy * nx;
            let row = &fg[base..(base + nx)];
            phase1_row(row, target, sx, out_chunk);
        },
    );

    // Phase 2: parabolic envelope along Y for each (iz, ix) column — parallel over z-slices.
    //
    // Each z-slice is an independent ny*nx-element contiguous chunk of g2:
    // chunk_idx = iz; within the closure all nx Y-columns for that slice are processed.
    //
    // Safety: `g1` is `&[f64]` (Sync); each closure writes to a disjoint
    // ny*nx-element chunk of g2 — no aliasing across threads.

    moirai::for_each_chunk_mut_enumerated_with::<moirai::Adaptive, _, _>(
        g2,
        ny * nx,
        |iz, out_slice| {
            let mut col_buf = vec![0.0f64; ny];
            let mut dt_buf = vec![0.0f64; ny];
            let mut envelope = Vec::with_capacity(ny);
            for ix in 0..nx {
                // Gather Y-column from g1 for this (iz, ix)
                for iy in 0..ny {
                    col_buf[iy] = g1[iz * ny * nx + iy * nx + ix];
                }
                meijster_row(&col_buf, sy, &mut envelope, &mut dt_buf);
                // Scatter results into this z-slice's output chunk
                for iy in 0..ny {
                    out_slice[iy * nx + ix] = dt_buf[iy];
                }
            }
        },
    );

    let finish = |i: usize, squared: f64, pixel: &mut f32| {
        if measure != Measure::Signed || fg[i] != target {
            let value = if measure == Measure::Squared {
                squared
            } else {
                squared.sqrt()
            };
            *pixel = if target {
                value as f32
            } else {
                -(value as f32)
            };
        }
    };
    if nz == 1 {
        for (i, pixel) in result.iter_mut().enumerate() {
            finish(i, g2[i], pixel);
        }
        return;
    }
    // Reuse the first-pass volume as transposed Z output. Each worker
    // gathers one column directly, eliminating the full input transpose.
    let n_cols = ny * nx;
    // One task reuses a gather buffer and an envelope across whole
    // columns. Each unit reads nz costs and writes nz squared distances.
    moirai::for_each_unit_task_mut_with::<moirai::Adaptive, _, _, _, _>(
        g1,
        nz,
        nz.saturating_mul(2 * size_of::<f64>()),
        || (vec![0.0; nz], Vec::with_capacity(nz)),
        |(costs, envelope), first, columns| {
            for (col, out) in (first..).zip(columns.chunks_exact_mut(nz)) {
                for (cost, &value) in costs.iter_mut().zip(g2[col..].iter().step_by(n_cols)) {
                    *cost = value;
                }
                meijster_row(costs, sz, envelope, out);
            }
        },
    );

    moirai::for_each_chunk_mut_enumerated_with::<moirai::Adaptive, _, _>(
        result,
        n_cols,
        |iz, plane| {
            for (j, (pixel, &squared)) in plane
                .iter_mut()
                .zip(g1[iz..].iter().step_by(nz))
                .enumerate()
            {
                finish(iz * n_cols + j, squared, pixel);
            }
        },
    );
}
