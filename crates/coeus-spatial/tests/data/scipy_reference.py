"""Rebuild the signed voxel-centre oracle with SciPy on a rectangular grid."""
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt

mask = ((np.arange(105).reshape(3, 5, 7) * 19 + 7) % 31) < 11
spacing = (2.25, 0.7, 1.125)
signed = distance_transform_edt(~mask, sampling=spacing) - distance_transform_edt(
    mask, sampling=spacing
)
np.savetxt(Path(__file__).with_suffix(".txt"), signed.reshape(-1), fmt="%.17g")
