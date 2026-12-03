use coeus_autograd::Var;
use coeus_core::{ComputeBackend, Scalar};

pub(super) fn load_weight_and_bias<T: Scalar, B: ComputeBackend + Default>(
    weight: &mut Var<T, B>,
    bias: &mut Option<Var<T, B>>,
    parameters: &[Var<T, B>],
) {
    // Validate the inventory before changing either field. Both convolution
    // families enumerate weight first and the optional bias second.
    assert_eq!(
        parameters.len(),
        1 + usize::from(bias.is_some()),
        "convolution parameter count must match the layer"
    );
    weight.clone_from(&parameters[0]);
    if let Some(bias) = bias {
        bias.clone_from(&parameters[1]);
    }
}
