use coeus_autograd::Var;
use coeus_nn::{
    init, Conv1d, Conv2d, Conv3d, ConvTranspose1d, ConvTranspose2d, ConvTranspose3d, Module,
    ModuleExt, ParameterLoadError, ReLU, Sequential,
};
use coeus_optim::{Optimizer, SGD};
use coeus_tensor::Tensor;
use tracing::info_span;
use tracing_subscriber::fmt::format::FmtSpan;

fn verify_sgd_reload<M: Module<f64>>(mut model: M, shape: &[usize], has_bias: bool) {
    let subscriber = tracing_subscriber::fmt()
        .with_test_writer()
        .with_span_events(FmtSpan::FULL)
        .finish();
    let _tracing = tracing::subscriber::set_default(subscriber);
    let (input, mut optimizer) = info_span!("arrange").in_scope(|| {
        let input = Var::new(Tensor::from_slice(shape, &[2.0]).unwrap(), false).unwrap();
        let optimizer = SGD::new(model.named_parameters(), 0.5, 0.0).unwrap();
        (input, optimizer)
    });
    let initial = if has_bias { &[4.0, 2.0][..] } else { &[4.0] };
    let updated = if has_bias { &[3.0, 1.5][..] } else { &[3.0] };
    let output_before = if has_bias { 10.0 } else { 8.0 };
    let output_after = if has_bias { 7.5 } else { 6.0 };
    let assert_stored = |model: &M, expected: &[f64]| {
        let stored = model.named_parameters();
        assert_eq!(stored.len(), expected.len());
        for (parameter, value) in stored.iter().zip(expected) {
            assert_eq!(
                parameter.var.tensor.as_slice(),
                &[*value],
                "stored parameter {}",
                parameter.name
            );
        }
    };

    // A single unit-sized window gives y = wx + b for both convolution forms.
    // Unit output cotangent gives dw = x = 2 and db = 1. With lr = 1/2 all
    // forward, gradient, and SGD quantities are exactly representable.
    let before = info_span!("act", operation = "forward_backward_sgd").in_scope(|| {
        let output = model.forward(&input).unwrap();
        output.backward().unwrap();
        optimizer.step().unwrap();
        output
    });
    info_span!("assert", operation = "before_reload").in_scope(|| {
        assert_eq!(before.tensor.shape(), shape);
        assert_eq!(before.tensor.as_slice(), &[output_before]);
        assert_eq!(optimizer.params.len(), updated.len());
        for (parameter, value) in optimizer.params.iter().zip(updated) {
            assert_eq!(parameter.var.tensor.as_slice(), &[*value]);
        }
        assert_stored(&model, initial);
    });

    let (wrong_count, wrong_name, after_rejection) =
        info_span!("act", operation = "reject_invalid_inventory").in_scope(|| {
            let wrong_count =
                model.load_named_parameters(&optimizer.params[..optimizer.params.len() - 1]);
            let mut renamed = optimizer.params.clone();
            renamed[0].name.push_str(".invalid");
            let wrong_name = model.load_named_parameters(&renamed);
            (wrong_count, wrong_name, model.forward(&input).unwrap())
        });
    info_span!("assert", operation = "invalid_inventory").in_scope(|| {
        assert!(matches!(
            wrong_count,
            Err(ParameterLoadError::Count { expected, actual })
                if expected == initial.len() && actual + 1 == expected
        ));
        assert!(matches!(
            wrong_name,
            Err(ParameterLoadError::Name { index: 0, .. })
        ));
        assert_stored(&model, initial);
        assert_eq!(after_rejection.tensor.as_slice(), &[output_before]);
    });

    let after = info_span!("act", operation = "reload_and_forward").in_scope(|| {
        model.load_named_parameters(&optimizer.params).unwrap();
        model.forward(&input).unwrap()
    });
    info_span!("assert", operation = "reloaded_values").in_scope(|| {
        assert_stored(&model, updated);
        assert_eq!(after.tensor.shape(), shape);
        assert_eq!(after.tensor.as_slice(), &[output_after]);
    });
}

fn initialize(weight: &mut Var<f64>, bias: Option<&mut Var<f64>>) {
    init::constant(weight, 4.0).unwrap();
    if let Some(bias) = bias {
        init::constant(bias, 2.0).unwrap();
    }
}

#[test]
fn conv_one_dimension() {
    let mut layer = Conv1d::new(1, 1, 1, true).unwrap();
    initialize(&mut layer.weight, layer.bias.as_mut());
    verify_sgd_reload(layer, &[1; 3], true);
}

#[test]
fn conv_two_dimensions_in_dynamic_sequence() {
    let mut layer = Conv2d::new(1, 1, 1, false).unwrap();
    initialize(&mut layer.weight, layer.bias.as_mut());
    let mut model = Sequential::new();
    model.add(ReLU).add(layer);
    verify_sgd_reload(model, &[1; 4], false);
}

#[test]
fn conv_three_dimensions_in_static_sequence() {
    let mut layer = Conv3d::new(1, 1, 1, true).unwrap();
    initialize(&mut layer.weight, layer.bias.as_mut());
    verify_sgd_reload(ReLU.append(layer), &[1; 5], true);
}

#[test]
fn conv_transpose_one_dimension() {
    let mut layer = ConvTranspose1d::new(1, 1, 1, false).unwrap();
    initialize(&mut layer.weight, layer.bias.as_mut());
    verify_sgd_reload(layer, &[1; 3], false);
}

#[test]
fn conv_transpose_two_dimensions_in_dynamic_sequence() {
    let mut layer = ConvTranspose2d::new(1, 1, 1, true).unwrap();
    initialize(&mut layer.weight, layer.bias.as_mut());
    let mut model = Sequential::new();
    model.add(ReLU).add(layer);
    verify_sgd_reload(model, &[1; 4], true);
}

#[test]
fn conv_transpose_three_dimensions_in_static_sequence() {
    let mut layer = ConvTranspose3d::new(1, 1, 1, false).unwrap();
    initialize(&mut layer.weight, layer.bias.as_mut());
    verify_sgd_reload(ReLU.append(layer), &[1; 5], false);
}
