use smallvec::SmallVec;

struct Axis<const N: usize> {
    coordinate: usize,
    last: usize,
    strides: [usize; N],
}

/// Walk several layouts in lockstep over one row-major shape.
///
/// At each step the lane offset equals its origin plus the dot product of
/// logical coordinates and strides. A carry removes the wrapped coordinate's
/// contribution before advancing the preceding axis. Zero strides suppress
/// a coordinate, including the axis supplied by an index tensor.
pub(super) struct Offsets<const N: usize> {
    remaining: usize,
    position: [usize; N],
    axes: SmallVec<[Axis<N>; 4]>,
}

impl<const N: usize> Offsets<N> {
    #[inline]
    pub(super) fn new(
        shape: &[usize],
        position: [usize; N],
        strides: impl Fn(usize) -> [usize; N],
    ) -> Self {
        let remaining = shape.iter().product();
        let axes = shape
            .iter()
            .enumerate()
            .filter(|&(_, &extent)| extent > 1)
            .map(|(axis, &extent)| Axis {
                coordinate: 0,
                last: extent - 1,
                strides: strides(axis),
            })
            .collect();
        Self {
            remaining,
            position,
            axes,
        }
    }
}

impl<const N: usize> Iterator for Offsets<N> {
    type Item = [usize; N];

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.remaining == 0 {
            return None;
        }
        let current = self.position;
        self.remaining -= 1;
        if self.remaining != 0 {
            for axis in self.axes.iter_mut().rev() {
                if axis.coordinate < axis.last {
                    axis.coordinate += 1;
                    for (offset, stride) in self.position.iter_mut().zip(axis.strides) {
                        *offset += stride;
                    }
                    break;
                }
                axis.coordinate = 0;
                for (offset, stride) in self.position.iter_mut().zip(axis.strides) {
                    *offset -= axis.last * stride;
                }
            }
        }
        Some(current)
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.remaining, Some(self.remaining))
    }
}

impl<const N: usize> ExactSizeIterator for Offsets<N> {}
