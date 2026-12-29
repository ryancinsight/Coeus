//! Freezing a sibling cannot change the derivative of a tracked input.
//! Compare every tracking subset with a fully tracked run, using fixtures
//! where each differentiable operand has a nonzero contribution. Analytic
//! and finite-difference tests check the derivative formulas separately.

use coeus_autograd as ad;
use coeus_core::{Float, FloatElement, MoiraiBackend, Shape};
use coeus_nn::{
    conv::ConvParams, normalization::batchnorm::BatchNorm, Conv, ConvDim, ConvTranspose, Module,
};
use coeus_tensor::Tensor;
use tracing::info_span;

type Input<'a, T = f64> = (&'a [usize], &'a [T]);
type Variable<T = f64> = ad::Var<T, MoiraiBackend>;

const LEFT: Input = (&[2, 2], &[0.125, 0.75, 0.5, 0.875]);
const RIGHT: Input = (&[2, 2], &[0.375, 0.125, 0.25, 0.25]);
const THIRD: Input = (&[2, 2], &[0.5, 0.25, 0.125, 0.75]);

fn check<T: Float + FloatElement>(
    operation: &str,
    inputs: &[Input<'_, T>],
    forward: fn(&[Variable<T>]) -> Variable<T>,
) {
    let _trace = super::trace();
    let mut reference = vec![Vec::new(); inputs.len()];
    let all = (1usize << inputs.len()) - 1;
    for mask in (0..=all).rev() {
        let _case = info_span!(
            "tracking",
            operation,
            mask,
            scalar = std::any::type_name::<T>()
        )
        .entered();
        let tracked = |i| mask & (1usize << i) != 0;
        let variables: Vec<_> = info_span!("arrange").in_scope(|| {
            inputs
                .iter()
                .enumerate()
                .map(|(i, &(shape, data))| {
                    ad::Var::new(Tensor::from_slice(shape, data).unwrap(), tracked(i)).unwrap()
                })
                .collect()
        });
        let (output, detached) = info_span!("act").in_scope(|| {
            let output = forward(&variables);
            let detached = {
                let _guard = ad::no_grad_guard();
                forward(&variables)
            };
            // A uniform seed would cancel some normalization adjoints.
            let seed: Vec<_> = std::iter::successors(Some(T::ONE), |&last| Some(last + T::ONE))
                .take(output.tensor.numel())
                .collect();
            output
                .backward_with_seed(Tensor::from_slice(output.tensor.shape(), &seed).unwrap())
                .unwrap();
            (output, detached)
        });
        info_span!("assert").in_scope(|| {
            assert!(detached.creator.is_none() && detached.grad.is_none());
            assert_eq!(output.tensor.as_slice(), detached.tensor.as_slice());
            assert_eq!(output.creator.is_some(), mask != 0);
            assert_eq!(output.grad.is_some(), mask != 0);
            for (i, variable) in variables.iter().enumerate() {
                let gradient = variable.grad();
                assert_eq!(gradient.is_some(), tracked(i));
                if let Some(gradient) = gradient {
                    assert_eq!(gradient.shape(), variable.tensor.shape());
                    let values = gradient.as_slice();
                    assert!(values.iter().copied().all(Float::is_finite));
                    assert!(
                        values.iter().any(|&x| x != T::ZERO),
                        "{operation} operand {i} has no signal"
                    );
                    if mask == all {
                        reference[i] = values.to_vec();
                    } else {
                        assert_eq!(values, reference[i], "{operation} operand {i}, mask {mask}");
                    }
                }
            }
        });
    }
}

#[test]
fn arithmetic_and_contractions() {
    let pair = [LEFT, RIGHT];
    check("add", &pair, |v| ad::add(&v[0], &v[1]).unwrap());
    check("sub", &pair, |v| ad::sub(&v[0], &v[1]).unwrap());
    check("mul", &pair, |v| ad::mul(&v[0], &v[1]).unwrap());
    check("div", &pair, |v| ad::div(&v[0], &v[1]).unwrap());
    check("remainder", &pair, |v| ad::remainder(&v[0], &v[1]).unwrap());
    check("atan2", &pair, |v| ad::atan2(&v[0], &v[1]).unwrap());
    check("pow_tensor", &pair, |v| {
        ad::pow_tensor(&v[0], &v[1]).unwrap()
    });
    check("minimum", &pair, |v| ad::minimum(&v[0], &v[1]).unwrap());
    check("maximum", &pair, |v| ad::maximum(&v[0], &v[1]).unwrap());
    check("hypot", &pair, |v| ad::hypot(&v[0], &v[1]).unwrap());
    check("matmul", &pair, |v| ad::matmul(&v[0], &v[1]).unwrap());
    check("einsum", &pair, |v| {
        ad::einsum("ij,jk->ik", &[&v[0], &v[1]]).unwrap()
    });
    check("einsum3", &[LEFT, RIGHT, THIRD], |v| {
        ad::einsum3("ij,jk,kl->il", &v[0], &v[1], &v[2]).unwrap()
    });
    let sparse: [Input; 2] = [(&[2], &[1., 2.]), RIGHT];
    check("sparse_matmul", &sparse, |v| {
        ad::sparse_matmul(
            &v[0],
            &Tensor::from_slice([2], &[1, 0]).unwrap(),
            &Tensor::from_slice([3], &[0, 1, 2]).unwrap(),
            Shape::from(vec![2, 2]),
            &v[1],
        )
        .unwrap()
    });
    check("sparse_matmul_coo", &sparse, |v| {
        ad::sparse_matmul_coo(
            &v[0],
            &Tensor::from_slice([2, 2], &[0, 1, 1, 0]).unwrap(),
            Shape::from(vec![2, 2]),
            &v[1],
        )
        .unwrap()
    });
}

#[test]
fn losses_and_distances() {
    let pair = [LEFT, RIGHT];
    check("binary_cross_entropy", &pair, |v| {
        ad::binary_cross_entropy(&v[0], &v[1], 0.0625).unwrap()
    });
    check("bce_with_logits", &pair, |v| {
        ad::bce_with_logits(&v[0], &v[1]).unwrap()
    });
    check(
        "kl_divergence",
        &[(&[2, 2], &[0.25_f64.ln(); 4]), RIGHT],
        |v| ad::kl_divergence(&v[0], &v[1]).unwrap(),
    );
    check("poisson_nll", &pair, |v| {
        ad::poisson_nll(&v[0], &v[1]).unwrap()
    });
    check(
        "soft_margin",
        &[LEFT, (&[2, 2], &[-1., 1., 1., -1.])],
        |v| ad::soft_margin(&v[0], &v[1]).unwrap(),
    );
    check("smooth_l1_loss", &pair, |v| {
        ad::smooth_l1_loss(&v[0], &v[1], 0.5).unwrap()
    });
    check("huber_loss", &pair, |v| {
        ad::huber_loss(&v[0], &v[1], 0.5).unwrap()
    });
    check("l1_loss", &pair, |v| ad::l1_loss(&v[0], &v[1]).unwrap());
    check("cosine_similarity", &pair, |v| {
        ad::cosine_similarity(&v[0], &v[1], 1, 1e-7).unwrap()
    });
    check("cosine_embedding_loss", &pair, |v| {
        ad::cosine_embedding_loss(&v[0], &v[1], &[1., -1.], 0.).unwrap()
    });
    check("pairwise_distance", &pair, |v| {
        ad::pairwise_distance(&v[0], &v[1], 2., 0.).unwrap()
    });
    check("margin_ranking_loss", &pair, |v| {
        ad::margin_ranking_loss(&v[0], &v[1], &[1., -1., -1., 1.], 0.5).unwrap()
    });
}

fn constant(shape: &[usize], data: &[f64]) -> Variable {
    ad::Var::new(Tensor::from_slice(shape, data).unwrap(), false).unwrap()
}

#[test]
fn routing_and_recomputation() {
    let pair = [LEFT, RIGHT];
    check("cat", &pair, |v| ad::cat(&[&v[0], &v[1]], 0).unwrap());
    check("stack", &pair, |v| ad::stack(&[&v[0], &v[1]], 1).unwrap());
    check("checkpoint", &pair, |v| {
        ad::checkpoint(v, |w| ad::mul(&w[0], &w[1])).unwrap()
    });
    check("checkpoint_with_params", &pair, |v| {
        ad::checkpoint_with_params(v, false, |w| ad::mul(&w[0], &w[1])).unwrap()
    });
    check("where_cond", &pair, |v| {
        ad::where_cond(&constant(&[2, 2], &[1., 0., 1., 0.]), &v[0], &v[1]).unwrap()
    });
    let indexed: [Input; 2] = [(&[4], LEFT.1), (&[2], &[1., 3.])];
    check("index_put", &indexed, |v| {
        ad::index_put(&v[0], &constant(&[2], &[1., 3.]), &v[1], false).unwrap()
    });
    check("scatter_add", &indexed, |v| {
        ad::scatter_add(&v[0], 0, &constant(&[2], &[1., 3.]), &v[1]).unwrap()
    });
    check(
        "linear_interpolation",
        &[(&[1, 1, 2, 2], LEFT.1), (&[1, 2, 1, 1], &[0.25, 0.75])],
        |v| ad::linear_interpolation::<_, 2, _, _>(&v[0], &v[1], coeus_ops::Replicate).unwrap(),
    );
    check(
        "grid_sample_3d",
        &[
            (&[1, 1, 2, 2, 2], &[0., 1., 2., 3., 4., 5., 6., 7.]),
            (&[1, 1, 1, 1, 3], &[0.25, -0.25, 0.5]),
        ],
        |v| ad::grid_sample_3d(&v[0], &v[1]).unwrap(),
    );
    check(
        "selective_scan",
        &[
            (&[1, 3, 2], &[0.5, 0.125, 0.25, 0.75, 0.25, 0.5]),
            (&[1, 3, 2], &[1., -1., 2., 0.5, -0.5, 1.5]),
        ],
        |v| ad::selective_scan(&v[0], &v[1]).unwrap(),
    );
}

#[test]
fn activation_attention_and_normalization() {
    let weight: Input = (&[2], &[1., 0.75]);
    let bias: Input = (&[2], &[1., 0.5]);
    check(
        "prelu",
        &[(&[2, 2], &[-1., 0.5, 0.25, -0.75]), weight],
        |v| ad::prelu(&v[0], &v[1]).unwrap(),
    );
    check(
        "sdp_attention",
        &[
            (&[1, 2, 2], LEFT.1),
            (&[1, 2, 2], RIGHT.1),
            (&[1, 2, 2], THIRD.1),
        ],
        |v| {
            ad::sdp_attention::<_, _, ad::NullMask>(&v[0], &v[1], &v[2], None, 0.5)
                .unwrap()
                .0
        },
    );
    check("rmsnorm", &[LEFT, weight], |v| {
        coeus_nn::RMSNorm::from_parts(v[1].clone(), 0.125)
            .unwrap()
            .forward(&v[0])
            .unwrap()
    });
    check("layernorm", &[LEFT, weight, bias], |v| {
        coeus_nn::LayerNorm::from_parts(v[1].clone(), v[2].clone(), 0.125)
            .unwrap()
            .forward(&v[0])
            .unwrap()
    });
}

// Build the real forward tensors and saved statistics via the NN entry points.
fn spatial<D: ConvDim, const N: usize>() {
    let mut shape = vec![1; N + 2];
    let kernel = shape.clone();
    shape[2] = 4;
    let input: Input = (&shape, LEFT.1);
    let bias: Input = (&[1], &[0.75]);
    let args = [input, (&kernel[..], &[1.25][..]), bias];
    check("conv", &args, |v| {
        Conv::<_, _, D>::from_vars(
            v[1].clone(),
            Some(v[2].clone()),
            ConvParams::new(1, 1, 1, 1, 0, 1),
        )
        .forward(&v[0])
        .unwrap()
    });
    check("conv_transpose", &args, |v| {
        ConvTranspose::<_, _, N> {
            weight: v[1].clone(),
            bias: Some(v[2].clone()),
            in_channels: 1,
            out_channels: 1,
            kernel_size: 1,
            stride: 1,
            padding: 0,
            output_padding: 0,
            dilation: 1,
        }
        .forward(&v[0])
        .unwrap()
    });
    check("batchnorm", &[input, (&[1], &[1.25]), bias], |v| {
        let mut layer = BatchNorm::<_, _, N>::from_parts(
            1,
            v[1].clone(),
            v[2].clone(),
            0.125,
            0.25,
            Tensor::zeros([1]).unwrap(),
            Tensor::ones([1]).unwrap(),
        )
        .unwrap();
        layer.set_training(true);
        layer.forward(&v[0]).unwrap()
    });
}

#[test]
fn spatial_layers() {
    spatial::<coeus_nn::conv::Dim1D, 1>();
    spatial::<coeus_nn::conv::Dim2D, 2>();
    spatial::<coeus_nn::conv::Dim3D, 3>();
}
