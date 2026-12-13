# Changelog

## 0.1.0 (2026-12-12)

First public release.

- `simulate_2d` and `simulate_3d`: PyTorch implementations of the scheme of k-Wave 1.3 `pstdElastic2D` and
  `pstdElastic3D` for CUDA, Apple MPS and CPU.
- Continuous-wave and arbitrary-waveform additive stress sources with k-Wave source scaling.
- Recording of maximum pressure and particle velocity, pressure time series and single-frequency phasors at
  sensor points, and field snapshots.
- Low-memory 3D path (about 47 full-grid float32 arrays) and an exact fluid reduction for zero shear speed.
- `smooth` and `optimal_pml_size`, matching k-Wave `smooth` and `getOptimalPMLSize`.
- Test suite against reference outputs of k-Wave 1.3 (MATLAB), with the scripts that generate them.
