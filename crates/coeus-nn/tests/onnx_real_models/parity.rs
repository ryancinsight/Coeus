//! Match the OpenCV vectors using the existing mixed absolute/relative contract.
// The benchmark's existing strict tolerance is absolute for |reference| <= 1
// and relative above it. This is an acceptance threshold, not a roundoff bound.
pub(super) const LIMIT: f32 = 1e-4;

#[derive(Default)]
pub(super) struct Errors {
    pub absolute: f32,
    pub scaled: f32,
}

impl Errors {
    pub fn include(&mut self, other: Self) {
        self.absolute = self.absolute.max(other.absolute);
        self.scaled = self.scaled.max(other.scaled);
    }
}

pub(super) fn compare(actual: &[f32], expected: &[f32]) -> Result<Errors, String> {
    if actual.is_empty() || actual.len() != expected.len() {
        return Err("invalid element count".into());
    }
    let mut errors = Errors::default();
    for (index, (&got, &reference)) in actual.iter().zip(expected).enumerate() {
        if !got.is_finite() || !reference.is_finite() {
            return Err(format!("nonfinite element {index}: {got} vs {reference}"));
        }
        let absolute = (got - reference).abs();
        let scaled = absolute / reference.abs().max(1.);
        if scaled >= LIMIT {
            return Err(format!(
                "element {index}: {got} vs {reference}, scaled error {scaled} >= {LIMIT}"
            ));
        }
        errors.include(Errors { absolute, scaled });
    }
    Ok(errors)
}
