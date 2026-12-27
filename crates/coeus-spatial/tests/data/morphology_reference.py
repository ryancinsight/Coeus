"""Generate the rectangular, off-centre morphology oracle with SciPy 1.18.1."""
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi

cases = [((5, 7), (2, 3), (0, 2)), ((3, 4, 5), (3, 2, 3), (1, 1, 0))]
rows = []
for shape, size, anchor in cases:
    data = np.arange(np.prod(shape)).reshape(shape)
    grey = ((data * 19 + 5) % 47 - 23).astype(np.float32)
    binary = grey % 5 < 2
    footprint = (np.arange(np.prod(size)).reshape(size) * 7 + 2) % 11 < 5
    origin = tuple(a - n // 2 for a, n in zip(anchor, size))
    for name in ("erosion", "dilation", "opening", "closing"):
        result = getattr(ndi, "binary_" + name)(
            binary, structure=footprint, origin=origin, border_value=0
        )
        rows.append(result.astype(int))
        for mode in ("reflect", "constant"):
            result = getattr(ndi, "grey_" + name)(
                grey, footprint=footprint, origin=origin, mode=mode, cval=-9
            )
            rows.append(result.astype(int))
Path(__file__).with_suffix(".txt").write_text(
    "".join(" ".join(map(str, row.ravel())) + "\n" for row in rows)
)
