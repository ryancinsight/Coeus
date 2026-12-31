pub(crate) fn close(a: f64, b: f64, tol: f64) {
    eunomia::assert_close!(a, b, eunomia::Tol::abs(tol));
}

pub(crate) fn assert_close_slice(label: &str, got: &[f64], expected: &[f64], tol: f64) {
    eunomia::assert_slice_close!(label, got, expected, eunomia::Tol::abs(tol));
}
