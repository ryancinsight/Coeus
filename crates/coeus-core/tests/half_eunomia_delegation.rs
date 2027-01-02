//! Exhaustive 65,536-encoding parity verification for `F16` and `Bf16`
//! operations delegated to `eunomia::FloatElement` (Coeus #873).

use coeus_core::dtype::{Float, FloatOps};
use eunomia::{Bf16, FloatElement, NumericElement, F16};

type OpCase<T> = (&'static str, fn(T) -> T, fn(T) -> T, fn(f64) -> f64, bool);

fn check_op_parity<T>(
    case: OpCase<T>,
    to_bits: fn(T) -> u16,
    from_bits: fn(u16) -> T,
    provider_valid: fn(T) -> bool,
) where
    T: Copy + FloatElement + NumericElement,
{
    let (name, actual_fn, provider_fn, f64_ref, exact_bits) = case;
    for raw in 0u16..=u16::MAX {
        let x = from_bits(raw);
        let actual = actual_fn(x);
        if provider_valid(x) {
            assert_eq!(
                to_bits(actual),
                to_bits(provider_fn(x)),
                "{name} raw={raw:#06x}: wrapper must match eunomia::FloatElement bit-for-bit"
            );
        } else {
            assert!(
                <T as NumericElement>::is_nan(actual),
                "{name} raw={raw:#06x}: out-of-domain input must return NaN (got {:#06x})",
                to_bits(actual)
            );
        }

        let expected = T::from_f64(f64_ref(<T as NumericElement>::to_f64(x)));
        let (a_bits, e_bits) = (to_bits(actual), to_bits(expected));
        let (a_nan, e_nan) = (
            <T as NumericElement>::is_nan(actual),
            <T as NumericElement>::is_nan(expected),
        );
        assert_eq!(
            a_nan, e_nan,
            "{name} raw={raw:#06x}: NaN mismatch (actual={a_bits:#06x}, ref={e_bits:#06x})"
        );
        if a_nan {
            continue;
        }
        let ulp = a_bits.abs_diff(e_bits);
        assert!(
            !exact_bits || a_bits == e_bits,
            "{name} raw={raw:#06x}: exact bit mismatch (actual={a_bits:#06x}, ref={e_bits:#06x})"
        );
        assert_eq!(
            a_bits, e_bits,
            "{name} raw={raw:#06x}: bit mismatch vs f64 ref (actual={a_bits:#06x}, ref={e_bits:#06x}, ulp={ulp})"
        );
    }
}

fn check_all_ops<T>(to_bits: fn(T) -> u16, from_bits: fn(u16) -> T)
where
    T: Copy + Float + FloatOps + FloatElement + NumericElement,
{
    let all_valid = |_: T| true;
    // eunomia#417: libm 0.2.16 acosh masks off the sign bit for negative x.
    let acosh_valid = |x: T| x >= <T as NumericElement>::ONE || <T as NumericElement>::is_nan(x);
    let cases: &[OpCase<T>] = &[
        ("floor", Float::floor, FloatElement::floor, f64::floor, true),
        ("ceil", Float::ceil, FloatElement::ceil, f64::ceil, true),
        ("round", Float::round, FloatElement::round, f64::round, true),
        ("trunc", Float::trunc, FloatElement::trunc, f64::trunc, true),
        (
            "signum",
            Float::signum,
            FloatElement::signum,
            f64::signum,
            true,
        ),
        (
            "exp2_op",
            FloatOps::exp2_op,
            FloatElement::exp2,
            f64::exp2,
            false,
        ),
        (
            "asin_op",
            FloatOps::asin_op,
            FloatElement::asin,
            f64::asin,
            false,
        ),
        (
            "acos_op",
            FloatOps::acos_op,
            FloatElement::acos,
            f64::acos,
            false,
        ),
        (
            "atan_op",
            FloatOps::atan_op,
            FloatElement::atan,
            f64::atan,
            false,
        ),
        (
            "log2_op",
            FloatOps::log2_op,
            FloatElement::log2,
            f64::log2,
            false,
        ),
        (
            "log10_op",
            FloatOps::log10_op,
            FloatElement::log10,
            f64::log10,
            false,
        ),
        (
            "atanh_op",
            FloatOps::atanh_op,
            FloatElement::atanh,
            f64::atanh,
            false,
        ),
        (
            "asinh_op",
            FloatOps::asinh_op,
            FloatElement::asinh,
            f64::asinh,
            false,
        ),
        (
            "expm1_op",
            FloatOps::expm1_op,
            FloatElement::exp_m1,
            f64::exp_m1,
            false,
        ),
        (
            "log1p_op",
            FloatOps::log1p_op,
            FloatElement::ln_1p,
            f64::ln_1p,
            false,
        ),
        ("exp2", Float::exp2, FloatElement::exp2, f64::exp2, false),
        ("log2", Float::log2, FloatElement::log2, f64::log2, false),
        (
            "log10",
            Float::log10,
            FloatElement::log10,
            f64::log10,
            false,
        ),
        ("asin", Float::asin, FloatElement::asin, f64::asin, false),
        ("acos", Float::acos, FloatElement::acos, f64::acos, false),
        ("atan", Float::atan, FloatElement::atan, f64::atan, false),
    ];
    for &case in cases {
        check_op_parity(case, to_bits, from_bits, all_valid);
    }
    check_op_parity(
        (
            "acosh_op",
            FloatOps::acosh_op,
            FloatElement::acosh,
            f64::acosh,
            false,
        ),
        to_bits,
        from_bits,
        acosh_valid,
    );
}

#[test]
fn exhaustive_f16_eunomia_delegation() {
    check_all_ops::<F16>(F16::to_bits, F16::from_bits);
}

#[test]
fn exhaustive_bf16_eunomia_delegation() {
    check_all_ops::<Bf16>(Bf16::to_bits, Bf16::from_bits);
}

#[test]
fn domain_boundaries_and_midpoint_ties() {
    for &val in &[-2.5_f64, -1.5, -1.0, -0.5, -0.0, 0.0, 0.5, 1.0, 1.5, 2.5] {
        let h = <F16 as FloatElement>::from_f64(val);
        let b = <Bf16 as FloatElement>::from_f64(val);
        assert_eq!(
            Float::floor(h).to_bits(),
            <F16 as FloatElement>::from_f64(val.floor()).to_bits()
        );
        assert_eq!(
            Float::ceil(h).to_bits(),
            <F16 as FloatElement>::from_f64(val.ceil()).to_bits()
        );
        assert_eq!(
            Float::round(h).to_bits(),
            <F16 as FloatElement>::from_f64(val.round()).to_bits()
        );
        assert_eq!(
            Float::trunc(h).to_bits(),
            <F16 as FloatElement>::from_f64(val.trunc()).to_bits()
        );
        assert_eq!(
            Float::floor(b).to_bits(),
            <Bf16 as FloatElement>::from_f64(val.floor()).to_bits()
        );
        assert_eq!(
            Float::ceil(b).to_bits(),
            <Bf16 as FloatElement>::from_f64(val.ceil()).to_bits()
        );
        assert_eq!(
            Float::round(b).to_bits(),
            <Bf16 as FloatElement>::from_f64(val.round()).to_bits()
        );
        assert_eq!(
            Float::trunc(b).to_bits(),
            <Bf16 as FloatElement>::from_f64(val.trunc()).to_bits()
        );
    }

    assert_eq!(
        FloatOps::atanh_op(F16::ONE).to_bits(),
        F16::INFINITY.to_bits()
    );
    assert_eq!(
        FloatOps::atanh_op(-F16::ONE).to_bits(),
        F16::NEG_INFINITY.to_bits()
    );
    assert_eq!(FloatOps::acosh_op(F16::ONE).to_bits(), F16::ZERO.to_bits());
    assert!(<F16 as NumericElement>::is_nan(FloatOps::acosh_op(
        F16::from_f64(0.5)
    )));
    // Exact negative witnesses from eunomia#417 (libm 0.2.16 sign-bit bug).
    assert!(<F16 as NumericElement>::is_nan(FloatOps::acosh_op(
        F16::from_bits(0xee63)
    )));
    assert!(<Bf16 as NumericElement>::is_nan(FloatOps::acosh_op(
        Bf16::from_bits(0xc5d1)
    )));
    assert_eq!(
        FloatOps::log1p_op(-F16::ONE).to_bits(),
        F16::NEG_INFINITY.to_bits()
    );
    assert_eq!(
        FloatOps::log2_op(F16::ZERO).to_bits(),
        F16::NEG_INFINITY.to_bits()
    );
    assert_eq!(
        FloatOps::log10_op(F16::from_bits(0x8000)).to_bits(),
        F16::NEG_INFINITY.to_bits()
    );
}
