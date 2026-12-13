# API reference

All public names are importable from the top-level package:

```python
from pstd_elastic import (Medium, StressSource, Sensor, Result, simulate_2d, simulate_3d,
                          smooth, cfl_time_step, optimal_pml_size, cw_ramp)
```

## Solvers

### `simulate_2d`

```python
simulate_2d(medium, dx, dt, nt, source, sensor=None, *, pml_size="auto", pml_alpha=2.0,
            mpml_ratio=0.1, pml_inside=False, device=None, progress=0) -> Result
```

Runs a 2D elastic simulation on an `(Nx, Ny)` grid.

| Argument | Meaning |
|---|---|
| `medium` | `Medium` with 2D arrays or scalars |
| `dx` | grid spacing [m], isotropic |
| `dt`, `nt` | time step [s] and number of steps |
| `source` | `StressSource` |
| `sensor` | `Sensor`; default records `p_max` over all steps |
| `pml_size` | `"auto"` (k-Wave `getOptimalPMLSize`), an int, or one int per axis |
| `pml_alpha` | absorption of the perfectly matched layer, as k-Wave `PMLAlpha` |
| `mpml_ratio` | multi-axial layer ratio, as k-Wave `MultiAxialPMLRatio` |
| `pml_inside` | `False`: layer outside the grid, medium edge-replicated (k-Wave `'PMLInside', false`) |
| `device` | `"cuda"`, `"mps"`, `"cpu"` or a `torch.device`; default picks the best available |
| `progress` | print a progress line every `progress` steps (0: silent) |

Pressure is `p = -(sxx + syy) / 2`. Raises `FloatingPointError` if a field becomes non-finite, which
usually means the time step is too large for the Kelvin–Voigt term.

### `simulate_3d`

```python
simulate_3d(medium, dx, dt, nt, source, sensor=None, *, pml_size="auto", pml_alpha=2.0,
            mpml_ratio=0.1, pml_inside=False, device=None, progress=0, force_full_scheme=False) -> Result
```

Same arguments for an `(Nx, Ny, Nz)` grid; pressure is `p = -(sxx + syy + szz) / 3`. If the shear speed
is zero everywhere, the exact fluid reduction is used (6 field arrays instead of 24) unless
`force_full_scheme=True`.

## Inputs

### `Medium`

```python
Medium(sound_speed_compression, sound_speed_shear, density,
       alpha_coeff_compression=0.0, alpha_coeff_shear=0.0)
```

Arrays of the grid shape or scalars; at least one must be an array. Speeds in m/s, density in kg/m³,
absorption in dB/(MHz² cm) with a frequency-squared power law. `Medium.shape` returns the grid shape.

### `StressSource`

```python
StressSource(mask, signal=None, amplitude=None, frequency=None, phase=0.0, ramp_cycles=4.0, order="F")
StressSource.cw(mask, amplitude, frequency, phase=0.0, ramp_cycles=4.0, order="F")
```

Additive normal-stress source `sxx = syy (= szz)` at the points of the boolean `mask`, scaled by
`2 dt c / (N dx)` as in k-Wave.

- **`StressSource.cw`:** drives `-amplitude * sin(2 pi f t + phase)` with a raised-cosine ramp over
  `ramp_cycles` periods. `amplitude` and `phase` can be scalars, per-point vectors, or maps of the grid
  shape.
- **`signal`:** explicit waveforms, shape `(Nt_s,)` shared by all points or `(n_points, Nt_s)`. These are
  the stress values, as k-Wave `source.sxx`.
- **Point order:** per-point rows follow `order`, `"F"` for column-major as MATLAB `find` or `"C"` for
  row-major.

### `Sensor`

```python
Sensor(record_start=0, p_max=True, u_max=False, mask=None, record_p=False,
       phasor_frequency=None, phasor_period_samples=None, snapshot_steps=(), order="F")
```

| Field | Records |
|---|---|
| `record_start` | first recorded step, 0-based (k-Wave `record_start_index - 1`) |
| `p_max` | maximum pressure over the grid |
| `u_max` | maximum of each velocity component over the grid |
| `mask`, `record_p` | pressure time series at the mask points |
| `mask`, `phasor_frequency` | complex pressure amplitude at that frequency (running DFT) |
| `phasor_period_samples` | samples per period; matches the bin of k-Wave `extractAmpPhase` |
| `snapshot_steps` | full pressure and velocity fields at these steps |

## Output

### `Result`

| Attribute | Content |
|---|---|
| `p_max` | `(Nx, Ny[, Nz])` maximum pressure [Pa] |
| `u_max` | tuple of velocity maxima [m/s] |
| `p` | `(n_points, nt - record_start)` pressure time series |
| `phasor` | `(n_points,)` complex amplitudes; `amplitude` and `phase` properties |
| `snapshots` | `{step: {"p": array, "u": (ux, uy[, uz])}}` |
| `dt`, `nt`, `pml_size` | run parameters |
| `elapsed_s` | wall time |
| `peak_memory_gib` | peak GPU memory (CUDA only) |

## Utilities

| Function | Purpose |
|---|---|
| `smooth(mat, restore_max=True, device="cpu")` | k-Wave `smooth`: Blackman-window filtering of a 2D or 3D array |
| `cfl_time_step(medium, dx, cfl=0.1)` | `cfl * dx / max(c_p)` |
| `optimal_pml_size(shape, pml_range=(10, 40))` | k-Wave `getOptimalPMLSize` for a layer outside the grid |
| `cw_ramp(f0, dt, nt, ramp_cycles)` | the raised-cosine ramp used by `StressSource.cw` |
