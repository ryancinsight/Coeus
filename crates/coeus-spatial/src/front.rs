//! Subvoxel crossing, Eikonal and upwind primitives for Cartesian fronts.
//! Derived from the RITK kernels at d1e2064, in storage order `[z, y, x]`.
use crate::{Grid3, KernelError};

/// Shared local Eikonal update: the arrival time at a sample from the nearest
/// neighbour on each axis, in storage order. `None` is an axis without one.
///
/// Returns `None` if no axis gives an arrival time.
#[must_use]
#[inline]
pub fn arrival(values: [Option<f64>; 3], sp: [f64; 3], speed: f64) -> Option<f64> {
    let mut nodes = [0, 1, 2].map(|i| (values[i].unwrap_or(f64::INFINITY), i));
    nodes.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut cc = -(1.0 / speed).powi(2);
    let (mut aa, mut bb) = (0.0f64, 0.0f64);
    let mut solution = None;
    for &(value, axis) in &nodes {
        if value < f64::INFINITY && solution.is_none_or(|time| time >= value) {
            let sf = (1.0 / sp[axis]).powi(2);
            aa += sf;
            bb += value * sf;
            cc += value * value * sf;
            let discrim = bb * bb - aa * cc;
            if discrim < 0.0 {
                break;
            }
            solution = Some((discrim.sqrt() + bb) / aa);
        } else {
            break;
        }
    }
    solution
}

/// Combine the nearest subvoxel intercept on each axis in ITK's order. `None` is an
/// axis that the surface does not cross.
///
/// Returns `None` if it crosses none.
#[must_use]
#[inline]
pub fn seed_distance(cuts: [Option<f64>; 3]) -> Option<f64> {
    let mut node = cuts.map(|cut| cut.unwrap_or(f64::INFINITY));
    node.sort_by(f64::total_cmp);
    let mut dsum = 0.0;
    for nd in node {
        if nd == f64::INFINITY {
            break;
        }
        dsum += 1.0 / (nd * nd);
    }
    (dsum > 0.0).then(|| 1.0 / dsum.sqrt())
}

/// One unit-speed relaxation of a signed distance field in physical units.
///
/// Supply the two adjacent values per axis, using None at a
/// boundary. Pass Some(band radius) first to interpolate the zero crossing on cut edges.
/// On later passes supply None to keep these seeds fixed and propagate their distances
/// by the same upwind quadratic as fast marching. This local operation
/// needs no heap, label image or conversion to a binary mask.
///
/// The caller supplies finite values and positive physical spacing.
#[must_use]
#[inline]
pub fn redistance_sample(
    centre: f64,
    neighbours: [[Option<f64>; 2]; 3],
    spacing: [f64; 3],
    initial_limit: Option<f64>,
) -> f64 {
    if centre == 0.0 {
        return centre;
    }
    let seed = initial_limit.is_some();
    let mut cuts = [None; 3];
    let mut adjacent = false;
    let mut nodes = [None; 3];
    for (axis, &[lo, hi]) in neighbours.iter().enumerate() {
        let near = match (lo, hi) {
            (Some(a), Some(b)) if centre < 0.0 => a.max(b),
            (Some(a), Some(b)) => a.min(b),
            (Some(a), None) | (None, Some(a)) => a,
            (None, None) => continue,
        };
        if near == 0.0 || near.is_sign_negative() != centre.is_sign_negative() {
            if !seed {
                return centre;
            }
            adjacent = true;
            cuts[axis] = Some(centre / (centre - near) * spacing[axis]);
        } else if seed && lo != hi {
            // Include the tangential slope for oblique planes. Ignoring an
            // uncut axis overestimates distance and shifts a tilted front.
            let span = hi.unwrap_or(centre) - lo.unwrap_or(centre);
            let width = if lo.is_some() && hi.is_some() {
                2.0
            } else {
                1.0
            };
            cuts[axis] = Some((centre / span).abs() * width * spacing[axis]);
        }
        nodes[axis] = Some(near.abs());
    }
    let magnitude = if adjacent {
        seed_distance(cuts).unwrap_or(centre.abs())
    } else if let Some(limit) = initial_limit {
        limit
    } else {
        arrival(nodes, spacing, 1.0).unwrap_or(f64::INFINITY)
    };
    if magnitude > 0.0 && magnitude.is_finite() {
        magnitude.copysign(centre)
    } else {
        centre
    }
}

/// Curvature flow, upwind speed and advection all vanish when the
/// six axial differences are zero. Mixed derivatives enter curvature
/// only through products with the central gradient.
#[inline]
pub fn flat_row(field: &[f64], grid: Grid3, z: usize, y: usize) -> bool {
    if field.len() != grid.count || z >= grid.dims[0] || y >= grid.dims[1] {
        return false;
    }
    let [nz, ny, nx] = grid.dims;
    let start = (z * ny + y) * nx;
    let value = field[start];
    let same = |i: usize| {
        let row = &field[i..i + nx];
        if row[0] != value || row[nx / 2] != value {
            return false;
        }
        // A reduction over the row lets the compiler compare several
        // neighbouring samples at once, with no approximate equality.
        row.iter()
            .fold(0_u8, |diff, &v| diff | u8::from(v != value))
            == 0
    };
    same(start)
        && (y == 0 || same(start - nx))
        && (y + 1 == ny || same(start + nx))
        && (z == 0 || same(start - ny * nx))
        && (z + 1 == nz || same(start + ny * nx))
}

/// Separable L1 upper bound before the local Euclidean correction.
/// Starting from the old field would let a flattened region act as a
/// second interface. Carry the sign at the destination, never the source.
fn extend_seeds(values: &mut [f64], grid: Grid3, spacing: [f64; 3]) {
    let [_, ny, nx] = grid.dims;
    for (a, stride) in [ny * nx, nx, 1].into_iter().enumerate() {
        let n = grid.dims[a];
        if n <= 1 {
            continue;
        }
        let h = spacing[a];
        for block in values.chunks_exact_mut(stride * n) {
            for i in stride..block.len() {
                let d = block[i].abs().min(block[i - stride].abs() + h);
                block[i] = d.copysign(block[i]);
            }
            for i in (0..block.len() - stride).rev() {
                let d = block[i].abs().min(block[i + stride].abs() + h);
                block[i] = d.copysign(block[i]);
            }
        }
    }
}

/// Freeze interpolated crossings, then relax three layers of neighbours.
/// The two evolution buffers alternate. No third image, active lists or
/// per-voxel labels. Only the PDE update enters either convergence metric.
pub fn maintain_distance(
    phi: &mut [f64],
    next: &mut [f64],
    grid: Grid3,
) -> Result<(), KernelError> {
    grid.check(phi.len())?;
    grid.check(next.len())?;
    if !phi.iter().all(|x| x.is_finite()) {
        return Err(KernelError::NotFinite);
    }

    let [nz, ny, nx] = grid.dims;
    // A zero sample is itself a seed, even on a domain face with all
    // other samples strictly positive. Negating phi must preserve that seed.
    if phi.iter().all(|&v| v > 0.) || phi.iter().all(|&v| v < 0.) {
        return Ok(());
    }
    let spacing = grid.spacing;
    let limit = [nz, ny, nx]
        .into_iter()
        .zip(spacing)
        .filter(|&(n, _)| n > 1)
        .map(|(n, h)| (0.5 * (n - 1) as f64).clamp(1.0, 10.0) * h)
        .fold(0.0, f64::max);
    let pass = |src: &[f64], dst: &mut [f64], initial: Option<f64>| {
        moirai::for_each_chunk_mut_enumerated_with::<moirai::Adaptive, _, _>(
            dst,
            ny * nx,
            |z, slice| {
                for (y, row) in slice.chunks_exact_mut(nx).enumerate() {
                    // A saturated row surrounded by the same plateau has
                    // no cut edge. Its unit-speed arrival would exceed the
                    // cap, so every pass maps the row back to itself.
                    let start = (z * ny + y) * nx;
                    if src[start].abs() == limit && flat_row(src, grid, z, y) {
                        row.fill(src[start]);
                        continue;
                    }
                    for (x, out) in row.iter_mut().enumerate() {
                        let neighbours = neighbours(src, grid, [z, y, x], start + x);
                        *out = redistance_sample(src[start + x], neighbours, spacing, initial)
                            .clamp(-limit, limit);
                    }
                }
            },
        );
    };
    pass(phi, next, Some(limit));
    extend_seeds(next, grid, spacing);
    pass(next, phi, None);
    pass(phi, next, None);
    pass(next, phi, None);
    Ok(())
}

#[inline]
fn neighbours(field: &[f64], grid: Grid3, at: [usize; 3], i: usize) -> [[Option<f64>; 2]; 3] {
    let [_, ny, nx] = grid.dims;
    let strides = [ny * nx, nx, 1];
    [0, 1, 2].map(|a| {
        [
            (at[a] > 0).then(|| field[i - strides[a]]),
            (at[a] + 1 < grid.dims[a]).then(|| field[i + strides[a]]),
        ]
    })
}

/// Godunov magnitude from backward and forward derivatives per physical unit.
/// Positive speed propagates from smaller values. Reverse the stencil for
/// contraction, including both differences at a merging ridge.
#[inline]
pub fn upwind(backward: [f64; 3], forward: [f64; 3], speed: f64) -> f64 {
    let (left, right) = if speed >= 0.0 {
        (backward, forward)
    } else {
        (forward, backward)
    };
    let square = |difference: f64| difference * difference;
    let [z, y, x] = [0, 1, 2].map(|a| square(left[a].max(0.0)) + square(right[a].min(0.0)));
    (z + y + x).sqrt()
}

/// Write one upwind magnitude per active index, preserving the caller's
/// band order. Only these sites and their axial neighbours are read.
/// Out-of-image differences are zero. No allocation or volume scan.
/// Validate the band and its halo before writing to the destination.
pub fn upwind_band(
    field: &[f64],
    grid: Grid3,
    sites: &[usize],
    speeds: &[f64],
    out: &mut [f64],
) -> Result<(), KernelError> {
    grid.check(field.len())?;
    if sites.len() != out.len()
        || sites.len() != speeds.len()
        || sites.iter().any(|&i| i >= field.len())
    {
        return Err(KernelError::Length);
    }
    if speeds.iter().any(|v| !v.is_finite()) {
        return Err(KernelError::NotFinite);
    }
    let [_, ny, nx] = grid.dims;
    let stencil = |i: usize| neighbours(field, grid, [i / (nx * ny), i / nx % ny, i % nx], i);
    for &i in sites {
        if !field[i].is_finite()
            || stencil(i)
                .iter()
                .flatten()
                .flatten()
                .any(|v| !v.is_finite())
        {
            return Err(KernelError::NotFinite);
        }
    }
    for ((&i, &speed), value) in sites.iter().zip(speeds).zip(out) {
        let ns = stencil(i);
        let mid = field[i];
        let back = [0, 1, 2].map(|a| (mid - ns[a][0].unwrap_or(mid)) / grid.spacing[a]);
        let forward = [0, 1, 2].map(|a| (ns[a][1].unwrap_or(mid) - mid) / grid.spacing[a]);
        *value = upwind(back, forward, speed);
    }
    Ok(())
}
