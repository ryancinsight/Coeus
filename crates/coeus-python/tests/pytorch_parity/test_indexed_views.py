"""CPU indexing parity for transposed operands and repeated coordinates."""

import pycoeus
import pytest

torch = pytest.importorskip("torch")
OPERATIONS = ("gather", "index_select", "scatter_add")


def _matrix_pair(values, *, track=False):
    actual = pycoeus.Tensor(values, [3, 2], requires_grad=track)
    expected = torch.tensor(values, dtype=torch.float64).reshape(3, 2)
    expected.requires_grad_(track)
    return actual, expected


def _index_pair(operation, *, out_of_range=False):
    last = 3 if out_of_range else 2
    if operation == "index_select":
        values = [2, 0, last]
        return pycoeus.Tensor(list(map(float, values)), [3]), torch.tensor(values, dtype=torch.long)
    # The two physical columns become rows through a zero-copy transpose.
    values = [2, 1, 0, 1, last, 0]
    return (
        pycoeus.Tensor(list(map(float, values)), [3, 2]).t(),
        torch.tensor(values, dtype=torch.long).reshape(3, 2).t(),
    )


@pytest.mark.parametrize("operation", OPERATIONS)
def test_transposed_repeated_index_values_and_gradients(operation):
    actual_leaf, expected_leaf = _matrix_pair([3., -4., 2., 7., -5., 6.], track=True)
    actual_indices, expected_indices = _index_pair(operation)
    actual_operands = [actual_leaf.t(), 1, actual_indices]
    expected_operands = [expected_leaf.t(), 1, expected_indices]
    actual_leaves, expected_leaves = [actual_leaf], [expected_leaf]
    if operation == "scatter_add":
        actual_src, expected_src = _matrix_pair([4., -3., 2., 5., 1., -2.], track=True)
        actual_operands.append(actual_src.t())
        expected_operands.append(expected_src.t())
        actual_leaves.append(actual_src)
        expected_leaves.append(expected_src)

    actual = getattr(pycoeus, operation)(*actual_operands)
    expected = getattr(torch, operation)(*expected_operands)
    actual.backward()
    expected.sum().backward()

    assert actual.shape == list(expected.shape)
    assert actual.data == expected.detach().flatten().tolist()
    for actual_input, expected_input in zip(actual_leaves, expected_leaves, strict=True):
        assert actual_input.grad == expected_input.grad.flatten().tolist()


@pytest.mark.parametrize("operation", OPERATIONS)
def test_upper_bound_is_rejected_on_cpu(operation):
    actual_leaf, expected_leaf = _matrix_pair([3., -4., 2., 7., -5., 6.])
    actual_indices, expected_indices = _index_pair(operation, out_of_range=True)
    actual_operands = [actual_leaf.t(), 1, actual_indices]
    expected_operands = [expected_leaf.t(), 1, expected_indices]
    if operation == "scatter_add":
        actual_src, expected_src = _matrix_pair([0.] * 6)
        actual_operands.append(actual_src.t())
        expected_operands.append(expected_src.t())

    # PyO3 transports the Rust kernel's range assertion across the binding.
    with pytest.raises(BaseException, match=rf"{operation}: index 3 out of bounds") as failure:
        getattr(pycoeus, operation)(*actual_operands)
    assert type(failure.value).__name__ == "PanicException"
    with pytest.raises((IndexError, RuntimeError), match=r"bounds|range"):
        getattr(torch, operation)(*expected_operands)
