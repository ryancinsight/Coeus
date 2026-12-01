//! Optional CPU PyTorch comparison using the linked binding, not a Cargo dylib.

use crate::operations::support::run_script;

#[test]
fn test_autodiff_comparison_pytorch() {
    run_script(
        r#"
import pycoeus

def compare():
    try:
        import torch
    except ModuleNotFoundError as error:
        if error.name != 'torch':
            raise
        print('PyTorch is not installed in the embedded interpreter; optional comparison not run.', flush=True)
        return

    batch, in_features, out_features = 128, 256, 64
    data = [i * 0.01 for i in range(batch * in_features)]
    targets = [1.0] * (batch * out_features)
    x = pycoeus.Tensor(data, [batch, in_features], requires_grad=True)
    y = pycoeus.Tensor(targets, [batch, out_features])
    layer = pycoeus.Linear(in_features, out_features, bias=True)

    tx = torch.tensor(data, dtype=torch.float64, device='cpu').reshape(batch, in_features).requires_grad_(True)
    ty = torch.tensor(targets, dtype=torch.float64, device='cpu').reshape(batch, out_features)
    tw = torch.tensor(list(layer.weight.data), dtype=torch.float64, device='cpu').reshape(out_features, in_features).requires_grad_(True)
    tb = torch.tensor(list(layer.bias.data), dtype=torch.float64, device='cpu').requires_grad_(True)

    loss = pycoeus.mse_loss(pycoeus.relu(layer.forward(x)), y)
    reference = torch.nn.functional.mse_loss(torch.relu(torch.nn.functional.linear(tx, tw, tb)), ty)
    loss.backward()
    reference.backward()
    assert abs(loss.data[0] - reference.item()) < 1e-4, 'loss'
    for name, actual, expected in (
        ('input', x.grad, tx.grad),
        ('weight', layer.weight.grad, tw.grad),
        ('bias', layer.bias.grad, tb.grad),
    ):
        expected_values = expected.flatten().tolist()
        assert len(actual) == len(expected_values), name
        for i, (a, b) in enumerate(zip(actual, expected_values)):
            assert abs(a - b) < 1e-4, (name, i, a, b)
    print('Embedded PyTorch comparison verified loss and all input, weight, and bias gradients.', flush=True)

compare()
"#,
    );
}
