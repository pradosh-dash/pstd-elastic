# pstd-elastic

`pstd-elastic` simulates compressional and shear waves in heterogeneous solids and fluids on NVIDIA GPUs
(CUDA), Apple silicon (MPS) or the CPU. It implements the pseudospectral elastic model of the
[k-Wave](http://www.k-wave.org) toolbox, `pstdElastic2D` and `pstdElastic3D`, in PyTorch, and reproduces
k-Wave's output to single-precision round-off.

![Overview](images/overview.png)

## Contents

- [Installation](installation.md)
- [Getting started](getting_started.md)
- [User guide](user_guide.md): the model, inputs, outputs, absorbing layer, devices and memory
- [API reference](api.md)
- [Coming from k-Wave](kwave_migration.md)
- [Examples](examples.md)
- [Validation against k-Wave](validation.md)
- [Performance](performance.md)

## At a glance

- **Same numerical model as k-Wave 1.3:**
  - staggered-grid Fourier derivatives;
  - a split-field perfectly matched layer with the multi-axial layer;
  - Kelvin–Voigt absorption.
- **Same answers:** relative L2 difference of about 10⁻⁶ from MATLAB k-Wave in every reference case,
  checked by the test suite.
- **Fast:** 16–17× faster than k-Wave in MATLAB on a 14-core CPU, on an RTX 4090 for 128³–192³ grids.
- **Fits large grids:** about 47 full-grid float32 arrays at peak, so a 24 GB card holds grids up to
  about 500³.
- **Exact fluid reduction:** with zero shear speed, a cheaper fluid path from the same code.
- **Light:** NumPy and PyTorch only.
