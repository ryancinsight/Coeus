"""Independent CPU reference for mutation.rs. Run with Python and CPU PyTorch."""

from pathlib import Path

import torch
from torch.utils.checkpoint import checkpoint


def leaf(values):
    return torch.tensor(values, dtype=torch.float64, requires_grad=True)


def block(x, w):
    return x * w + x


def check_gradients():
    expected = torch.tensor(
        [float(n) for n in Path(__file__).with_name("gradients.txt").read_text().split()],
        dtype=torch.float64,
    )
    for replay in (False, True):
        x, w = leaf([1, 2, 3, 4]), leaf([3, -2, 7, 0])
        y = checkpoint(block, x, w, use_reentrant=False) if replay else block(x, w)
        y.backward(torch.tensor([1, -2, 0.5, 3], dtype=torch.float64))
        actual = torch.cat([y.detach(), x.grad, w.grad])
        assert torch.equal(actual.view(torch.int64), expected.view(torch.int64)), actual


def check_mutation(case):
    x, w = leaf([1, 2, 3, 4]), leaf([3] * 4)
    a = x * 2
    if case == "K2":
        y = checkpoint(block, x, w, use_reentrant=False)
        target = x
    elif case == "M1b":
        y, target = x * w, x
    else:
        y, target = a * w, a[1:3] if case == "A3" else a
    saved = target._version
    # Bypass the leaf guard deliberately to exercise the saved-value check.
    with torch.no_grad():
        target[0] = 99
    assert target._version == saved + 1
    try:
        y.sum().backward()
    except RuntimeError as exc:
        if "version" not in str(exc) or "inplace" not in str(exc):
            raise
    else:
        raise AssertionError(f"{case}: stale graph accepted")


if __name__ == "__main__":
    check_gradients()
    for name in ("M1", "M1b", "A3", "K2"):
        check_mutation(name)
    # Intentional difference from Coeus COW. PyTorch aliases are write-through.
    base = torch.tensor([1, 2, 3, 4])
    view = base[1:3]
    saved = view._version
    base[1] = 99
    assert view.tolist() == [99, 3] and view._version == saved + 1
    print(f"PyTorch {torch.__version__}: eager, checkpoint, M1, M1b, A3, K2, T0 passed")
