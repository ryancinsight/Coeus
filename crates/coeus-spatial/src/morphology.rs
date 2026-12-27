//! Flat N-dimensional morphology. Storage is row-major, last axis contiguous.
//! Erosion samples at x + offset. Dilation reflects the footprint about its
//! anchor and samples at x - offset, including for even and asymmetric masks.

use aequitas::{
    systems::si::{dimensions, quantities::Length},
    unit::Unit,
};
use gaia_cartesian::CartesianSampling;

/// Each stage of a composed operation uses the same boundary rule.
#[derive(Debug, Clone, Copy)]
pub enum Operation {
    /// Minimum over the footprint.
    Erode,
    /// Maximum over the reflected footprint.
    Dilate,
    /// Erode, then dilate.
    Open,
    /// Dilate, then erode.
    Close,
}

/// Flat morphology of finite f32 samples.
#[derive(Debug, Clone, Copy)]
pub enum Samples {
    /// Nonzero is true. Outside is false. The result contains zeros and ones.
    Binary,
    /// Preserve intensities. Reflect about the outer face of the last voxel.
    Grayscale,
    /// Preserve intensities. Use the given finite value beyond the image.
    Constant(f32),
}

/// A reusable, checked structuring element and tensor shape.
#[derive(Clone, Debug)]
pub struct Plan<const D: usize> {
    shape: [usize; D],
    count: usize,
    offsets: Vec<[isize; D]>,
}

fn volume<const D: usize>(shape: [usize; D]) -> Result<usize, &'static str> {
    if D == 0 || shape.contains(&0) {
        return Err("expected a positive rank and nonempty axes");
    }
    shape
        .into_iter()
        .try_fold(1usize, usize::checked_mul)
        .filter(|&n| n <= isize::MAX as usize / size_of::<f32>())
        .ok_or("shape exceeds addressable storage")
}

fn coordinate<const D: usize>(mut i: usize, shape: [usize; D]) -> [usize; D] {
    let mut at = [0; D];
    for a in (0..D).rev() {
        at[a] = i % shape[a];
        i /= shape[a];
    }
    at
}

impl<const D: usize> Plan<D> {
    /// Compile a flat mask with a zero-based anchor. The anchor may be inactive.
    /// For the SciPy zero-origin convention use floor(size / 2) on each axis.
    pub fn new(
        shape: [usize; D],
        size: [usize; D],
        mask: &[bool],
        anchor: [usize; D],
    ) -> Result<Self, &'static str> {
        if volume(size)? != mask.len() || (0..D).any(|a| anchor[a] >= size[a]) {
            return Err("invalid footprint size or anchor");
        }
        Self::compile(
            shape,
            size,
            anchor,
            Some(mask.iter().filter(|&&set| set).count()),
            |i, _| mask[i],
        )
    }

    /// A closed ball in physical space, using Gaia sampling in unit U.
    pub fn ball<U: Unit<dimensions::Length>>(
        grid: CartesianSampling<f64, U, D>,
        radius: Length,
    ) -> Result<Self, &'static str> {
        let r = radius.in_unit::<U>();
        if !r.is_finite() || r < 0.0 {
            return Err("expected a finite nonnegative physical radius");
        }
        let h = grid.spacing_in_unit();
        let mut anchor = [0; D];
        for a in 0..D {
            let extent = (r / h[a]).floor();
            if extent > (isize::MAX / 4) as f64 {
                return Err("physical footprint is too large");
            }
            // Division can round down below a closed boundary even when
            // multiplying the next index by h gives exactly r.
            let k = extent as usize;
            anchor[a] = k + usize::from((k + 1) as f64 * h[a] <= r);
        }
        Self::compile(
            grid.shape(),
            anchor.map(|n| 2 * n + 1),
            anchor,
            None,
            |_, offset| {
                offset
                    .iter()
                    .zip(h)
                    .fold(0.0_f64, |d, (&x, h)| d.hypot(x as f64 * h))
                    <= r
            },
        )
    }

    fn compile(
        shape: [usize; D],
        size: [usize; D],
        anchor: [usize; D],
        selected: Option<usize>,
        include: impl Fn(usize, &[isize; D]) -> bool,
    ) -> Result<Self, &'static str> {
        let count = volume(shape)?;
        let n = volume(size)?;
        let mut offsets = Vec::new();
        offsets
            .try_reserve_exact(selected.unwrap_or(n))
            .map_err(|_| "footprint allocation failed")?;
        for i in 0..n {
            let at = coordinate(i, size);
            let delta = std::array::from_fn(|a| at[a] as isize - anchor[a] as isize);
            if include(i, &delta) {
                offsets.push(delta);
            }
        }
        if offsets.is_empty() {
            return Err("empty structuring element");
        }
        offsets.shrink_to_fit();
        Ok(Self {
            shape,
            count,
            offsets,
        })
    }

    /// Expected input shape.
    pub const fn shape(&self) -> [usize; D] {
        self.shape
    }

    /// Number of scratch elements needed by apply_into.
    pub const fn scratch_len(&self, op: Operation) -> usize {
        match op {
            Operation::Erode | Operation::Dilate => 0,
            Operation::Open | Operation::Close => self.count,
        }
    }

    /// Allocate the output and, for a two-stage operation, one temporary field.
    pub fn apply(
        &self,
        input: &[f32],
        op: Operation,
        samples: Samples,
    ) -> Result<Vec<f32>, &'static str> {
        if input.len() != self.count {
            return Err("wrong input length");
        }
        let mut out = vec![0.; self.count];
        self.apply_into(
            input,
            op,
            samples,
            &mut out,
            &mut vec![0.; self.scratch_len(op)],
        )?;
        Ok(out)
    }

    /// Reuse caller storage without allocating. Validate before writing to either buffer.
    pub fn apply_into(
        &self,
        input: &[f32],
        op: Operation,
        samples: Samples,
        out: &mut [f32],
        scratch: &mut [f32],
    ) -> Result<(), &'static str> {
        if input.len() != self.count
            || out.len() != self.count
            || scratch.len() < self.scratch_len(op)
        {
            return Err("wrong buffer length");
        }
        if matches!(samples,Samples::Constant(c) if !c.is_finite())
            || input.iter().any(|x| !x.is_finite())
        {
            return Err("expected finite samples and boundary");
        }
        let pass = |src: &[f32], dst: &mut [f32], dilate: bool| match samples {
            Samples::Binary => self.pass::<true>(src, dst, dilate, Some(0.)),
            Samples::Grayscale => self.pass::<false>(src, dst, dilate, None),
            Samples::Constant(c) => self.pass::<false>(src, dst, dilate, Some(c)),
        };
        let dilate = matches!(op, Operation::Dilate | Operation::Close);
        if self.scratch_len(op) == 0 {
            pass(input, out, dilate);
        } else {
            let tmp = &mut scratch[..self.count];
            pass(input, tmp, dilate);
            pass(tmp, out, !dilate);
        }
        Ok(())
    }

    // Resolve all outer axes once per contiguous run. Only the two tails
    // of a shifted row can require per-sample boundary addressing.
    fn pass<const BINARY: bool>(
        &self,
        src: &[f32],
        dst: &mut [f32],
        dilate: bool,
        fill: Option<f32>,
    ) {
        let width = self.shape[D - 1];
        let shift = |x: isize| if dilate { -x } else { x };
        let combine = |p: &mut f32, x: f32| {
            let x = if BINARY { f32::from(x != 0.) } else { x };
            *p = if dilate { p.max(x) } else { p.min(x) };
        };
        for (r, row) in dst.chunks_exact_mut(width).enumerate() {
            let at = coordinate(r * width, self.shape);
            row.fill(if dilate {
                f32::NEG_INFINITY
            } else {
                f32::INFINITY
            });
            'element: for offset in &self.offsets {
                let mut line = 0;
                for a in 0..D - 1 {
                    let n = self.shape[a];
                    let x = at[a] as isize + shift(offset[a]);
                    if let Some(c) = fill {
                        if x < 0 || x as usize >= n {
                            for p in &mut *row {
                                combine(p, c);
                            }
                            continue 'element;
                        }
                    }
                    line = line * n + reflect(x, n);
                }
                let source = &src[line * width..(line + 1) * width];
                let dx = shift(offset[D - 1]);
                let lo = (-dx).clamp(0, width as isize) as usize;
                let hi = (width as isize - dx).clamp(0, width as isize) as usize;
                if hi > lo {
                    let start = (lo as isize + dx) as usize;
                    for (p, &v) in row[lo..hi].iter_mut().zip(&source[start..]) {
                        combine(p, v);
                    }
                }
                for x in (0..lo).chain(hi..width) {
                    combine(
                        &mut row[x],
                        fill.unwrap_or_else(|| source[reflect(x as isize + dx, width)]),
                    );
                }
            }
        }
    }
}

#[inline]
fn reflect(x: isize, n: usize) -> usize {
    if x >= 0 && (x as usize) < n {
        return x as usize;
    }
    let i = x.rem_euclid((2 * n) as isize) as usize;
    i.min(2 * n - 1 - i)
}
