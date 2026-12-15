//! Coeus numeric-trait impls (`Scalar`/`FloatOps`/`CpuUnaryDispatch`) for the
//! SSOT [`eunomia::Complex`]. The complex *type* and its arithmetic live in
//! eunomia (the datatype vocabulary); coeus owns only the coeus-specific trait
//! surface over it. Consolidates the former coeus-local `Complex` definition.

use crate::dtype::traits::{private, Float, FloatOps, Scalar};
use eunomia::Complex;
use eunomia::FloatElement;

impl<T: Float + core::ops::Neg<Output = T>> private::Sealed for Complex<T> {}

impl<T: Float + FloatElement + core::ops::Neg<Output = T>> FloatOps for Complex<T> {
    #[inline(always)]
    fn exp_op(self) -> Self {
        self.exp()
    }

    #[inline(always)]
    fn log_op(self) -> Self {
        self.ln()
    }

    #[inline(always)]
    fn exp2_op(self) -> Self {
        self.exp2()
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
        panic!("erf not supported on complex types")
    }

    #[inline(always)]
    fn erfc_op(self) -> Self {
        panic!("erfc not supported on complex types")
    }

    #[inline(always)]
    fn lgamma_op(self) -> Self {
        panic!("lgamma not supported on complex types")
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
        panic!("gelu not supported on complex types")
    }

    #[inline(always)]
    fn sigmoid_op(self) -> Self {
        let one = Self::ONE;
        let exp_neg_z = Self {
            re: T::ZERO - self.re,
            im: T::ZERO - self.im,
        }
        .exp_op();
        one / (one + exp_neg_z)
    }
}

impl<T: Float + FloatElement + core::ops::Neg<Output = T>> Scalar for Complex<T> {
    #[inline(always)]
    fn sqrt_val(self) -> Self {
        self.sqrt()
    }

    #[inline(always)]
    fn abs_val(self) -> Self {
        let mag = self.norm();
        Self {
            re: mag,
            im: T::ZERO,
        }
    }

    #[inline(always)]
    fn total_add(self, rhs: Self) -> Self {
        self + rhs
    }

    #[inline(always)]
    fn total_mul(self, rhs: Self) -> Self {
        self * rhs
    }
}

impl<T: Float + FloatElement + core::ops::Neg<Output = T>> crate::dtype::CpuUnaryDispatch
    for Complex<T>
{
    #[inline]
    fn eval_unary(op: crate::dtype::CpuUnaryOp, x: Self) -> Self {
        use crate::dtype::{CpuUnaryOp, FloatOps, Scalar};
        match op {
            CpuUnaryOp::Relu => panic!("Relu not supported on complex types"),
            CpuUnaryOp::ReluGrad => panic!("ReluGrad not supported on complex types"),
            CpuUnaryOp::Sigmoid => x.sigmoid_op(),
            CpuUnaryOp::SigmoidGrad => x * (Self::ONE - x),
            CpuUnaryOp::Tanh => x.tanh_op(),
            CpuUnaryOp::TanhGrad => Self::ONE - x * x,
            CpuUnaryOp::Gelu => panic!("Gelu not supported on complex types"),
            CpuUnaryOp::GeluGrad => panic!("GeluGrad not supported on complex types"),
            CpuUnaryOp::Sin => x.sin_op(),
            CpuUnaryOp::Cos => x.cos_op(),
            CpuUnaryOp::Tan => x.tan_op(),
            CpuUnaryOp::Asin => x.asin_op(),
            CpuUnaryOp::Acos => x.acos_op(),
            CpuUnaryOp::Atan => x.atan_op(),
            CpuUnaryOp::Sinh => x.sinh_op(),
            CpuUnaryOp::Cosh => x.cosh_op(),
            CpuUnaryOp::Log2 => x.log2_op(),
            CpuUnaryOp::Log10 => x.log10_op(),
            CpuUnaryOp::Exp2 => x.exp2_op(),
            CpuUnaryOp::Atanh => x.atanh_op(),
            CpuUnaryOp::Asinh => x.asinh_op(),
            CpuUnaryOp::Acosh => x.acosh_op(),
            CpuUnaryOp::Expm1 => x.expm1_op(),
            CpuUnaryOp::Log1p => x.log1p_op(),
            CpuUnaryOp::Erf => x.erf_op(),
            CpuUnaryOp::Erfc => x.erfc_op(),
            CpuUnaryOp::Lgamma => x.lgamma_op(),
            CpuUnaryOp::Exp => x.exp_op(),
            CpuUnaryOp::Log => x.log_op(),
            CpuUnaryOp::Neg => -x,
            CpuUnaryOp::Abs => x.abs_val(),
            CpuUnaryOp::Sqrt => x.sqrt_val(),
            CpuUnaryOp::Recip => Self::ONE / x,
            CpuUnaryOp::Sign => {
                // Scale before taking the norm so even (MAX, MAX) has a direction.
                let a = eunomia::NumericElement::abs(x.re);
                let b = eunomia::NumericElement::abs(x.im);
                let scale = if a > b { a } else { b };
                if a == T::ZERO && b == T::ZERO {
                    return Self::ZERO;
                }
                let x = Self::new(x.re / scale, x.im / scale);
                let mag = x.norm();
                Self::new(x.re / mag, x.im / mag)
            }
            _ => panic!("Unary operation not supported for Complex"),
        }
    }
}
