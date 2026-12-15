//! Independent Python cmath references at two non-real inputs.
use coeus_core::{Complex, SequentialBackend};
use coeus_ops::{elementwise_unary, elementwise_unary_assign, UnaryOp};
use coeus_tensor::Tensor;

#[test]
fn complex_cpu_unary_matches_cmath() {
    let backend = SequentialBackend::new();
    let values = [Complex::new(0.25_f64, -0.5), Complex::new(-2.0, 0.75)];
    let input = Tensor::from_slice([1, 2], &values).expect("input");
    for (op, expected) in [
        (
            UnaryOp::Exp2,
            [
                (1.118_499_362_848_947_7, -0.403_946_453_975_762_8),
                (0.216_972_135_732_833_6, 0.124_189_743_197_789_22),
            ],
        ),
        (
            UnaryOp::Expm1,
            [
                (0.126_838_314_709_181_4, -0.615_594_576_977_006_6),
                (-0.900_976_679_689_884_7, 0.092_249_774_652_811_4),
            ],
        ),
        (
            UnaryOp::Log1p,
            [
                (0.297_353_553_873_346_4, -0.380_506_377_112_364_9),
                (0.223_143_551_314_209_76, 2.498_091_544_796_509),
            ],
        ),
        (
            UnaryOp::Log2,
            [
                (-0.839_035_952_556_318_9, -1.597_277_964_688_108_8),
                (1.094_912_279_440_008_6, 4.014_763_475_011_43),
            ],
        ),
        (
            UnaryOp::Log10,
            [
                (-0.252_574_989_159_952_97, -0.480_828_578_784_234),
                (0.329_601_438_732_265_5, 1.208_564_231_474_600_6),
            ],
        ),
        (
            UnaryOp::Tan,
            [
                (0.198_055_449_951_349_58, -0.485_487_281_024_135_3),
                (0.445_501_321_436_741_76, 1.253_427_171_334_683_8),
            ],
        ),
        (
            UnaryOp::Sinh,
            [
                (0.221_688_164_149_574_82, -0.494_485_780_933_195),
                (-2.653_733_389_380_83, 2.564_458_405_835_377),
            ],
        ),
        (
            UnaryOp::Cosh,
            [
                (0.905_150_150_559_606_8, -0.121_108_796_043_811_65),
                (2.752_756_709_690_945_3, -2.472_208_631_182_566),
            ],
        ),
        (
            UnaryOp::Asin,
            [
                (0.224_328_452_634_667_5, -0.492_675_683_420_770_6),
                (-1.171_062_488_448_351_6, 1.410_578_897_558_334),
            ],
        ),
        (
            UnaryOp::Acos,
            [
                (1.346_467_874_160_229_2, 0.492_675_683_420_770_6),
                (2.741_858_815_243_248, -1.410_578_897_558_334),
            ],
        ),
        (
            UnaryOp::Atan,
            [
                (0.314_398_143_207_716_5, -0.500_370_000_052_531_1),
                (-1.149_203_829_710_703_7, 0.138_250_137_204_175_87),
            ],
        ),
        (
            UnaryOp::Asinh,
            [
                (0.281_396_056_245_292_74, -0.501_608_853_275_500_8),
                (-1.492_521_031_988_021_8, 0.326_770_402_782_327_4),
            ],
        ),
        (
            UnaryOp::Acosh,
            [
                (0.492_675_683_420_770_6, -1.346_467_874_160_229_2),
                (1.410_578_897_558_334, 2.741_858_815_243_248),
            ],
        ),
        (
            UnaryOp::Atanh,
            [
                (0.200_586_618_131_234_32, -0.484_254_490_329_966_2),
                (-0.452_890_524_131_058_7, 1.371_535_103_961_686_5),
            ],
        ),
        (
            UnaryOp::Exp,
            [
                (1.126_838_314_709_181_4, -0.615_594_576_977_006_6),
                (0.099_023_320_310_115_32, 0.092_249_774_652_811_4),
            ],
        ),
        (
            UnaryOp::Log,
            [
                (-0.581_575_404_902_840_4, -1.107_148_717_794_090_4),
                (0.758_935_359_454_304_9, 2.782_821_983_319_221),
            ],
        ),
        (
            UnaryOp::Sin,
            [
                (0.278_979_128_350_261_5, -0.504_895_714_387_995),
                (-1.177_252_179_310_876_6, -0.342_204_506_634_880_17),
            ],
        ),
        (
            UnaryOp::Cos,
            [
                (1.092_570_804_731_917_6, 0.128_921_041_728_098_26),
                (-0.538_778_353_248_732_4, 0.747_730_488_384_954),
            ],
        ),
        (
            UnaryOp::Tanh,
            [
                (0.312_420_692_502_588_75, -0.504_500_702_698_564),
                (-0.996_747_399_904_603_3, 0.036_432_889_375_718_32),
            ],
        ),
        (
            UnaryOp::Sqrt,
            [
                (0.636_009_824_757_034_5, -0.393_075_688_878_711_64),
                (0.260_768_993_871_379_2, 1.438_054_403_756_927_2),
            ],
        ),
    ] {
        let out = elementwise_unary(&input, &backend, op).expect("unary");
        let mut assigned = input.clone();
        elementwise_unary_assign(&mut assigned, &backend, op).expect("assign");
        assert_eq!(input.as_slice(), &values);
        assert_eq!(assigned.as_slice(), out.as_slice());
        assert_eq!(out.shape(), input.shape());
        for (z, (x, y)) in out.as_slice().iter().zip(expected) {
            assert!(
                (z.re - x).abs() < 2e-14 && (z.im - y).abs() < 2e-14,
                "{op:?}: {z:?}"
            );
        }
    }
}

#[test]
fn extreme_tensor_values() {
    let backend = SequentialBackend::new();
    let input = Tensor::from_slice(
        [2],
        &[Complex::new(400.0_f64, 0.25), Complex::new(-4.0, -0.0)],
    )
    .expect("input");
    let out = elementwise_unary(&input, &backend, UnaryOp::Tanh).expect("tanh");
    assert_eq!(out.as_slice()[0].re, 1.0);
    let out = elementwise_unary(&input, &backend, UnaryOp::Sqrt).expect("sqrt");
    assert_eq!(out.as_slice()[1].im, -2.0);
}

#[test]
fn complex_scalar_dispatch_extremes() {
    let backend = SequentialBackend::new();
    let input = Tensor::from_slice(
        [3],
        &[
            Complex::new(f64::MAX, f64::MAX),
            Complex::new(1e200, 0.0),
            Complex::new(f64::NAN, 0.0),
        ],
    )
    .expect("input");
    let run = |op| elementwise_unary(&input, &backend, op).expect("unary");
    let sign = run(UnaryOp::Sign);
    assert!((sign.as_slice()[0].re - core::f64::consts::FRAC_1_SQRT_2).abs() < 1e-15);
    assert!(sign.as_slice()[2].re.is_nan());
    assert_eq!(run(UnaryOp::Abs).as_slice()[1].re, 1e200);
    assert_eq!(run(UnaryOp::Recip).as_slice()[1].re, 1e-200);
    assert!(run(UnaryOp::Neg).as_slice()[1].im.is_sign_negative());
}
