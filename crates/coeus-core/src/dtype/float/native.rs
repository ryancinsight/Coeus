use crate::dtype::traits::{private, Float, FloatOps, Scalar};
use eunomia::FloatElement;

macro_rules! impl_scalar_float_native {
    ($t:ty) => {
        impl private::Sealed for $t {}
        impl Scalar for $t {
            #[inline(always)]
            fn sqrt_val(self) -> Self {
                self.sqrt()
            }
            #[inline(always)]
            fn abs_val(self) -> Self {
                self.abs()
            }
            #[inline(always)]
            fn total_add(self, rhs: Self) -> Self {
                self + rhs
            }
            #[inline(always)]
            fn total_mul(self, rhs: Self) -> Self {
                self * rhs
            }
            #[inline]
            fn add_slice(a: &[Self], b: &[Self], out: &mut [Self]) {
                if hermes_simd::elementwise_add::<$t>(a, b, out).is_err() {
                    for ((o, &x), &y) in out.iter_mut().zip(a.iter()).zip(b.iter()) {
                        *o = x + y;
                    }
                }
            }
            #[inline]
            fn sub_slice(a: &[Self], b: &[Self], out: &mut [Self]) {
                if hermes_simd::elementwise_sub::<$t>(a, b, out).is_err() {
                    for ((o, &x), &y) in out.iter_mut().zip(a.iter()).zip(b.iter()) {
                        *o = x - y;
                    }
                }
            }
            #[inline]
            fn mul_slice(a: &[Self], b: &[Self], out: &mut [Self]) {
                if hermes_simd::elementwise_mul::<$t>(a, b, out).is_err() {
                    for ((o, &x), &y) in out.iter_mut().zip(a.iter()).zip(b.iter()) {
                        *o = x * y;
                    }
                }
            }
            #[inline]
            fn div_slice(a: &[Self], b: &[Self], out: &mut [Self]) {
                if hermes_simd::elementwise_div::<$t>(a, b, out).is_err() {
                    for ((o, &x), &y) in out.iter_mut().zip(a.iter()).zip(b.iter()) {
                        *o = x / y;
                    }
                }
            }
            #[inline]
            fn dot_slice(a: &[Self], b: &[Self]) -> Self {
                assert_eq!(a.len(), b.len(), "dot_slice: length mismatch");
                match hermes_simd::dot::<$t>(a, b) {
                    Ok(value) => value,
                    Err(_) => {
                        let mut acc = 0.0 as Self;
                        for (&x, &y) in a.iter().zip(b.iter()) {
                            acc += x * y;
                        }
                        acc
                    }
                }
            }
            #[inline]
            fn scale_slice(data: &mut [Self], scalar: Self) {
                hermes_simd::scale::<$t>(data, scalar);
            }
            #[inline]
            fn axpy_slice(alpha: Self, x: &[Self], out: &mut [Self]) {
                assert_eq!(x.len(), out.len(), "axpy_slice: length mismatch");
                if hermes_simd::axpy::<$t>(alpha, x, out).is_err() {
                    for (o, &xi) in out.iter_mut().zip(x.iter()) {
                        *o += alpha * xi;
                    }
                }
            }
            #[inline]
            fn sum_slice(s: &[Self]) -> Self {
                hermes_simd::sum::<$t>(s)
            }
            #[inline]
            fn min_slice(s: &[Self]) -> Self {
                hermes_simd::min::<$t>(s)
            }
            #[inline]
            fn max_slice(s: &[Self]) -> Self {
                hermes_simd::max::<$t>(s)
            }
        }
        impl FloatOps for $t {
            #[inline(always)]
            fn exp_op(self) -> Self {
                self.exp()
            }
            #[inline(always)]
            fn exp2_op(self) -> Self {
                self.exp2()
            }
            #[inline(always)]
            fn log_op(self) -> Self {
                self.ln()
            }
            #[inline(always)]
            fn tanh_op(self) -> Self {
                self.tanh()
            }
            #[inline(always)]
            fn sin_op(self) -> Self {
                self.sin()
            }
            #[inline(always)]
            fn cos_op(self) -> Self {
                self.cos()
            }
            #[inline(always)]
            fn erf_op(self) -> Self {
                FloatElement::erf(self)
            }
            #[inline(always)]
            fn erfc_op(self) -> Self {
                FloatElement::erfc(self)
            }
            #[inline(always)]
            fn lgamma_op(self) -> Self {
                FloatElement::lgamma(self)
            }
            #[inline(always)]
            fn tan_op(self) -> Self {
                self.tan()
            }
            #[inline(always)]
            fn asin_op(self) -> Self {
                self.asin()
            }
            #[inline(always)]
            fn acos_op(self) -> Self {
                self.acos()
            }
            #[inline(always)]
            fn atan_op(self) -> Self {
                self.atan()
            }
            #[inline(always)]
            fn sinh_op(self) -> Self {
                self.sinh()
            }
            #[inline(always)]
            fn cosh_op(self) -> Self {
                self.cosh()
            }
            #[inline(always)]
            fn log2_op(self) -> Self {
                self.log2()
            }
            #[inline(always)]
            fn log10_op(self) -> Self {
                self.log10()
            }
            #[inline(always)]
            fn atanh_op(self) -> Self {
                self.atanh()
            }
            #[inline(always)]
            fn asinh_op(self) -> Self {
                self.asinh()
            }
            #[inline(always)]
            fn acosh_op(self) -> Self {
                self.acosh()
            }
            #[inline(always)]
            fn expm1_op(self) -> Self {
                self.exp_m1()
            }
            #[inline(always)]
            fn log1p_op(self) -> Self {
                self.ln_1p()
            }
            #[inline(always)]
            fn gelu_op(self) -> Self {
                let half = <$t as FloatElement>::from_f64(0.5);
                let one = <$t as FloatElement>::from_f64(1.0);
                let inv_sqrt_two = <$t as FloatElement>::from_f64(core::f64::consts::FRAC_1_SQRT_2);
                half * self * (one + (self * inv_sqrt_two).erf_op())
            }
            #[inline(always)]
            fn sigmoid_op(self) -> Self {
                1.0 / (1.0 + (-self).exp())
            }
        }
        impl Float for $t {
            #[inline]
            fn norm_slice(values: &[Self]) -> Self {
                use hermes_simd::SimdArch;
                #[cfg(target_arch = "aarch64")]
                if hermes_simd::Neon::is_runtime_supported() {
                    return super::norm::reduce::<Self, hermes_simd::Neon>(values);
                }
                #[cfg(target_arch = "x86_64")]
                {
                    if hermes_simd::Avx512::is_runtime_supported() {
                        return super::norm::reduce::<Self, hermes_simd::Avx512>(values);
                    }
                    if hermes_simd::Avx2::is_runtime_supported() {
                        return super::norm::reduce::<Self, hermes_simd::Avx2>(values);
                    }
                }
                super::norm::reduce::<Self, hermes_simd::Scalar>(values)
            }

            const MAX: Self = <$t>::MAX;
            const MIN_POSITIVE: Self = <$t>::MIN_POSITIVE;
            const NAN: Self = <$t>::NAN;
            const NEG_INFINITY: Self = <$t>::NEG_INFINITY;
            const INFINITY: Self = <$t>::INFINITY;
            #[inline(always)]
            fn floor(self) -> Self {
                self.floor()
            }
            #[inline(always)]
            fn ceil(self) -> Self {
                self.ceil()
            }
            #[inline(always)]
            fn round(self) -> Self {
                self.round()
            }
            #[inline(always)]
            fn trunc(self) -> Self {
                self.trunc()
            }
            #[inline(always)]
            fn fract(self) -> Self {
                self.fract()
            }
            #[inline(always)]
            fn abs(self) -> Self {
                self.abs()
            }
            #[inline(always)]
            fn signum(self) -> Self {
                self.signum()
            }
            #[inline(always)]
            fn sqrt(self) -> Self {
                self.sqrt()
            }
            #[inline(always)]
            fn exp(self) -> Self {
                self.exp()
            }
            #[inline(always)]
            fn exp2(self) -> Self {
                self.exp2()
            }
            #[inline(always)]
            fn ln(self) -> Self {
                self.ln()
            }
            #[inline(always)]
            fn log2(self) -> Self {
                self.log2()
            }
            #[inline(always)]
            fn log10(self) -> Self {
                self.log10()
            }
            #[inline(always)]
            fn sin(self) -> Self {
                self.sin()
            }
            #[inline(always)]
            fn cos(self) -> Self {
                self.cos()
            }
            #[inline(always)]
            fn tan(self) -> Self {
                self.tan()
            }
            #[inline(always)]
            fn asin(self) -> Self {
                self.asin()
            }
            #[inline(always)]
            fn acos(self) -> Self {
                self.acos()
            }
            #[inline(always)]
            fn atan(self) -> Self {
                self.atan()
            }
            #[inline(always)]
            fn sinh(self) -> Self {
                self.sinh()
            }
            #[inline(always)]
            fn cosh(self) -> Self {
                self.cosh()
            }
            #[inline(always)]
            fn tanh(self) -> Self {
                self.tanh()
            }
            #[inline(always)]
            fn powf(self, n: Self) -> Self {
                self.powf(n)
            }
            #[inline(always)]
            fn powi(self, exp: i32) -> Self {
                self.powi(exp)
            }
            #[inline(always)]
            fn is_integer(self) -> bool {
                self == self.trunc() && self.is_finite()
            }
            #[inline(always)]
            fn is_nan(self) -> bool {
                self.is_nan()
            }
            #[inline(always)]
            fn is_infinite(self) -> bool {
                self.is_infinite()
            }
            #[inline(always)]
            fn is_finite(self) -> bool {
                self.is_finite()
            }
        }
    };
}

impl_scalar_float_native!(f32);
impl_scalar_float_native!(f64);
