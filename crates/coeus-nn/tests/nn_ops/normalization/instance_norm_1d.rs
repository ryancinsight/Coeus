//! Shape contract and independent seeded derivative checks for InstanceNorm1d.
use coeus_autograd::Var;
use coeus_core::{FloatElement, SequentialBackend};
use coeus_nn::{InstanceNorm1d, Module, ModuleError};
use coeus_tensor::Tensor;
use eunomia::{Bf16, F16};

#[test]
fn validate_before_reduction() -> Result<(), Box<dyn std::error::Error>> {
    let mut layer = InstanceNorm1d::<f64, SequentialBackend>::new(2, 1e-5)?;
    for training in [true, false] {
        layer.train(training);
        for shape in [vec![2, 1], vec![3, 2, 1]] {
            let length = shape[shape.len() - 1];
            let x = Var::new(Tensor::zeros(shape)?, true)?;
            assert!(matches!(layer.forward(&x),
                Err(ModuleError::InsufficientElements { module:"InstanceNorm1d", minimum:2, actual }) if actual == length));
        }
        for shape in [vec![2, 0], vec![3, 2, 0]] {
            let x = Var::new(Tensor::zeros(shape.clone())?, true)?;
            let y = layer.forward(&x)?;
            assert_eq!(y.tensor.shape(), shape.as_slice());
            y.backward()?;
            assert_eq!(x.grad().expect("tracked input").shape(), shape.as_slice());
            for p in layer.parameters() {
                assert_eq!(p.grad().expect("tracked affine").as_slice(), &[0., 0.]);
            }
        }
        for shape in [vec![3, 2], vec![1, 3, 2]] {
            let x = Var::new(Tensor::zeros(shape)?, false)?;
            assert!(matches!(
                layer.forward(&x),
                Err(ModuleError::ChannelMismatch {
                    expected: 2,
                    actual: 3,
                    ..
                })
            ));
        }
        for shape in [vec![2], vec![1, 2, 2, 2]] {
            let x = Var::new(Tensor::zeros(shape)?, false)?;
            assert!(matches!(
                layer.forward(&x),
                Err(ModuleError::InvalidRank { .. })
            ));
        }
        for shape in [vec![2, 2], vec![1, 2, 3], vec![2, 3], vec![2, 2, 2]] {
            let x = Var::new(Tensor::ones(shape.clone())?, false)?;
            let y = layer.forward(&x)?;
            assert_eq!(y.tensor.shape(), shape.as_slice());
            assert!(y.tensor.as_slice().iter().all(|&v| v == 0.0));
        }
    }
    Ok(())
}

const X: [f64; 8] = [-2., 1., 3., 0., 5., -1., 2., 2.];
const G: [f64; 8] = [1., -0.5, 2., 0.25, -1., 2., 0.5, 1.];
const W: [f64; 2] = [1.5, -0.75];
const B: [f64; 2] = [0.25, 0.5];
const EPS: f64 = 1e-5;

// Scalar f64 reference. Differentiate the weighted objective numerically,
// independently of LayerNormNode and of the tensor reduction implementation.
fn reference(p: &[f64]) -> Vec<f64> {
    let mut y = Vec::new();
    for (c, row) in p[..8].chunks_exact(4).enumerate() {
        let mean = row.iter().sum::<f64>() / 4.;
        let var = row.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / 4.;
        y.extend(
            row.iter()
                .map(|v| p[8 + c] * (v - mean) / (var + EPS).sqrt() + p[10 + c]),
        );
    }
    y
}

fn expected() -> Vec<f64> {
    let p = [&X[..], &W, &B].concat();
    let mut result = reference(&p);
    for i in 0..p.len() {
        let loss = |delta| {
            let mut q = p.clone();
            q[i] += delta;
            reference(&q).iter().zip(G).map(|(y, g)| y * g).sum::<f64>()
        };
        result.push((loss(1e-5) - loss(-1e-5)) / 2e-5);
    }
    result
}

macro_rules! check_precision {
    ($name:ident, $ty:ty, $wide:expr, $tol:expr) => {
        #[test]
        fn $name() -> Result<(), Box<dyn std::error::Error>> {
            let convert = <$ty as FloatElement>::from_f64;
            let mut layer = InstanceNorm1d::<$ty, SequentialBackend>::new(2, EPS)?;
            layer.weight.tensor = Tensor::from_slice([2], &W.map(convert))?;
            layer.bias.tensor = Tensor::from_slice([2], &B.map(convert))?;
            for shape in [vec![2, 4], vec![1, 2, 4]] {
                for training in [true, false] {
                    layer.train(training);
                    layer.zero_grad()?;
                    let x = Var::new(Tensor::from_slice(shape.clone(), &X.map(convert))?, true)?;
                    let y = layer.forward(&x)?;
                    assert_eq!(y.tensor.shape(), shape.as_slice());
                    y.backward_with_seed(Tensor::from_slice(shape.clone(), &G.map(convert))?)?;
                    let dx = x.grad().expect("tracked input");
                    assert_eq!(dx.shape(), shape.as_slice());
                    let dw = layer.weight.grad().expect("tracked scale");
                    let db = layer.bias.grad().expect("tracked shift");
                    let actual = [
                        y.tensor.as_slice(),
                        dx.as_slice(),
                        dw.as_slice(),
                        db.as_slice(),
                    ]
                    .concat();
                    let target = expected();
                    assert_eq!(actual.len(), target.len());
                    for (i, (v, r)) in actual.into_iter().zip(target).enumerate() {
                        let a: f64 = ($wide)(v);
                        assert!((a - r).abs() < $tol, "{shape:?} index {i}: {a} vs {r}");
                    }
                }
            }
            Ok(())
        }
    };
}
check_precision!(double, f64, f64::from, 1e-9);
check_precision!(single, f32, f64::from, 2e-6);
check_precision!(half, F16, |v: F16| f64::from(v.to_f32()), 0.006);
check_precision!(bfloat, Bf16, |v: Bf16| f64::from(v.to_f32()), 0.04);
