//! Mandatory controls for the opt-in external fixtures.
use super::{
    fixture::{Manifest, Spec},
    parity::{compare, LIMIT},
    trace,
};
use tracing::info_span;

#[test]
fn rejects_incomplete_or_ambiguous_manifests() {
    let _guard = trace();
    let valid = info_span!("arrange")
        .in_scope(|| "input\tin.bin\t1,2\ncv2_median_ms\t1\noutput\ty\tout.bin\t1,2");
    let manifest = info_span!("act").in_scope(|| Manifest::parse(valid).expect("valid manifest"));
    info_span!("assert").in_scope(|| {
        assert_eq!(manifest.input.file, "in.bin");
        assert_eq!(manifest.input.shape, [1, 2]);
        assert_eq!(manifest.median.to_bits(), 1.0_f64.to_bits());
        assert!(manifest.matches(&["y".into()]));
        assert!(!manifest.matches(&["z".into()]));
        assert!(!manifest.matches(&["y".into(), "z".into()]));
        let more = Manifest::parse(&format!("{valid}\noutput\tz\tz.bin\t2")).expect("two outputs");
        assert!(more.matches(&["z".into(), "y".into()]));
        assert!(!more.matches(&["y".into(), "y".into()]));
        for bad in [
            valid.replace("output\ty\tout.bin\t1,2", ""),
            valid.replace("input\tin.bin\t1,2\n", ""),
            valid.replace("cv2_median_ms\t1", "cv2_median_ms\tNaN"),
            valid.replace("output\ty", "output\t"),
            format!("{valid}\noutput\ty\tother.bin\t1,2"),
            format!("{valid}\ninput\tx.bin\t1,2"),
            format!("{valid}\ncv2_median_ms\t2"),
            format!("{valid}\nunknown"),
            format!("{valid}\noutput\tz"),
            valid.replace("1,2", &format!("{},2", usize::MAX)),
            valid.replace("1,2", "1,0"),
        ] {
            assert!(Manifest::parse(&bad).is_err(), "{bad:?}");
        }
    });
}

#[test]
fn rejects_invalid_lengths_and_nonfinite_data_on_either_side() {
    let _guard = trace();
    let spec = info_span!("arrange").in_scope(|| Spec::new("fixture", "1,2").expect("shape"));
    let bytes = [1.0_f32.to_le_bytes(), (-2.0_f32).to_le_bytes()].concat();
    let values = info_span!("act").in_scope(|| spec.decode(&bytes).expect("valid data"));
    info_span!("assert").in_scope(|| {
        assert_eq!(values, [1.0, -2.0]);
        for len in [0, 4, 7] {
            assert!(spec.decode(&bytes[..len]).is_err());
        }
        assert!(spec.decode(&[0; 12]).is_err());
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(spec
                .decode(&[bad.to_le_bytes(), 1.0_f32.to_le_bytes()].concat())
                .is_err());
            assert!(compare(&[bad], &[1.]).is_err());
            assert!(compare(&[1.], &[bad]).is_err());
        }
        assert!(compare(&[], &[]).is_err());
        assert!(compare(&values, &values[..1]).is_err());
    });
}

#[test]
fn scaled_error_keeps_the_strict_existing_boundary() {
    let _guard = trace();
    let below = info_span!("arrange").in_scope(|| LIMIT.next_down());
    let accepted = info_span!("act").in_scope(|| compare(&[below, -below, -8.0], &[0., 0., -8.]));
    info_span!("assert").in_scope(|| {
        assert_eq!(
            accepted.expect("below limit").scaled.to_bits(),
            below.to_bits()
        );
        for error in [LIMIT, LIMIT.next_up()] {
            assert!(compare(&[error], &[0.]).is_err());
            assert!(compare(&[-error], &[0.]).is_err());
        }
        assert!(compare(&[-8. + 2. * LIMIT], &[-8.]).is_ok());
    });
}
