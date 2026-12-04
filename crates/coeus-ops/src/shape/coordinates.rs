use coeus_core::Shape;

/// Reusable row-major coordinates for one shape. Small ranks fit inline.
pub(super) struct Coordinates<'a> {
    shape: &'a [usize],
    scratch: Shape,
}

impl<'a> Coordinates<'a> {
    #[inline]
    pub(super) fn new(shape: &'a [usize]) -> Self {
        let scratch = std::iter::repeat_n(0, shape.len()).collect();
        Self { shape, scratch }
    }

    /// Decode a valid flat index. Each remainder selects the last remaining
    /// axis and the quotient indexes its prefix. An empty extent admits no
    /// flat indices. A scalar's sole flat index decodes to the empty tuple.
    #[inline]
    pub(super) fn decode(&mut self, mut flat: usize) -> &mut [usize] {
        for (&extent, coordinate) in self.shape.iter().zip(self.scratch.iter_mut()).rev() {
            *coordinate = flat % extent;
            flat /= extent;
        }
        &mut self.scratch
    }
}
