# coeus-spatial

Kernels on Cartesian grids of any physical spacing, for contiguous host buffers:

- exact Euclidean distance maps, plain, squared or signed;
- flat morphology with any footprint or a ball given in physical units;
- the local steps of fast marching, level-set redistancing and upwind schemes.

```rust
use coeus_spatial::{distance_map, Grid3, Measure};

// One row of four samples, 0.5 mm apart. Axes are in storage order [z, y, x].
let grid = Grid3::new([1, 1, 4], [1.0, 1.0, 0.5])?;
let distance = distance_map(&[true, false, false, false], grid, Measure::Euclidean)?;
assert_eq!(distance, [0.0, 0.5, 1.0, 1.5]);
# Ok::<(), coeus_spatial::KernelError>(())
```

Grids can also come from `gaia_cartesian::CartesianSampling`, which carries its unit of
length. `coeus_ops::spatial` offers the same kernels for Coeus tensors.
