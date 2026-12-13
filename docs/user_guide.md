# User guide

## The model

`pstd-elastic` solves the linear elastic wave equations for particle velocity **u** and stress **σ** in an
isotropic, heterogeneous medium:

- ρ ∂**u**/∂t = ∇·**σ**
- ∂**σ**/∂t = λ (∇·**u**) **I** + μ (∇**u** + ∇**u**ᵀ) + Kelvin–Voigt terms

The Lamé parameters come from the wave speeds: μ = ρ c_s² and λ = ρ c_p² − 2μ. Absorption follows the
Kelvin–Voigt model of k-Wave's elastic solvers. The absorption coefficients are given in dB/(MHz² cm) and
follow a frequency-squared power law.

Derivatives are computed with FFTs on staggered grids. Each field is split by derivative direction, so the
perfectly matched layer can damp each split separately. Pressure is reported as minus the mean normal stress:

- p = −(σxx + σyy)/2 in 2D;
- p = −(σxx + σyy + σzz)/3 in 3D.

## Inputs

### Medium

`Medium(sound_speed_compression, sound_speed_shear, density, alpha_coeff_compression=0, alpha_coeff_shear=0)`.

- Each field is an array of the grid shape or a scalar. At least one must be an array, to fix the grid.
- Set the shear speed to 0 in fluids.
- In 3D, a medium with zero shear speed everywhere switches automatically to the exact fluid reduction.

### Grid and time

Pass a scalar `dx` (isotropic spacing), the time step `dt` and the number of steps `nt`.

- `cfl_time_step(medium, dx, cfl)` returns `cfl * dx / max(c_p)`.
- k-Wave's elastic examples use a CFL number of 0.1.
- The explicit Kelvin–Voigt term limits the stable step on fine grids with strong absorption. If the
  solver stops with a non-finite field, reduce `cfl`.

### Source

`StressSource` adds a normal stress σxx = σyy (= σzz) at the points of `mask`, scaled as in k-Wave by
2 dt c_p / (N dx), where N is the number of dimensions.

- `StressSource.cw(mask, amplitude, frequency, phase=0, ramp_cycles=4)` drives
  σ = −amplitude · sin(2πft + phase) with a raised-cosine ramp. `amplitude` and `phase` can be:
  - scalars;
  - per-point vectors;
  - maps of the grid shape.
- `StressSource(mask, signal)` takes explicit waveforms, either one row shared by every point or one row per
  point.
  - A shared row is scaled with the sound speed at the first source point, as k-Wave does.
  - After the end of the signal, the source is off.

Per-point rows follow column-major order (`order="F"`, as MATLAB `find`) unless `order="C"`.

### Sensor

`Sensor(record_start=0, p_max=True, u_max=False, mask=None, record_p=False, phasor_frequency=None,
phasor_period_samples=None, snapshot_steps=(), order="F")`.

- `record_start` is the 0-based first recorded step, which is k-Wave's `record_start_index - 1`.
- `p_max` and `u_max` cover the whole grid.
- `record_p` stores the pressure time series at the points of `mask`, with shape (n_points, nt − record_start).
- `phasor_frequency` accumulates the complex pressure amplitude at that frequency with a running DFT, so no
  time series is stored.
  - A steady signal A sin(ωt + φ) gives A e^{i(φ − π/2)}, with t measured from `record_start`.
  - To use the same DFT bin as k-Wave's `extractAmpPhase`, set `phasor_period_samples = round(1 / (f dt))`
    and record a whole number of periods.
- `snapshot_steps` stores the pressure and velocity fields at the given steps.

## Absorbing layer

- **Default:** the layer lies outside the grid (`pml_inside=False`) and the medium is extended by edge
  replication. The layer size is chosen per axis so that the padded size has small prime factors
  (`pml_size="auto"`, k-Wave `getOptimalPMLSize`).
- **Layer inside the grid:** set `pml_inside=True` with an explicit `pml_size`.
- **Strength:** `pml_alpha` (default 2) and `mpml_ratio` (multi-axial layer, default 0.1) have the same
  meaning as in k-Wave.

## Output

`simulate_2d` and `simulate_3d` return a `Result` with the following fields:

- `p_max`, `u_max`, `p`, `phasor`, `snapshots`, as recorded;
- `amplitude` and `phase`, derived from `phasor`;
- `dt`, `nt`, `pml_size` and `elapsed_s`;
- `peak_memory_gib` on CUDA.

Arrays are NumPy arrays on the user grid; the layer is excluded when it lies outside the grid.

## Devices and memory

- **Device choice:** `device=None` picks CUDA, then MPS, then the CPU. Computation is in single precision.
  Medium preparation runs in double precision, on the CPU when the device is MPS.
- **Memory in 3D (elastic):** peak memory is about 47 full-grid float32 arrays including the layer, which
  is about 3 GiB for 256³ and 25 GiB for 512³.
- **Memory in 3D (fluid reduction):** it needs about half of that.

## Differences from k-Wave

- Only additive normal-stress sources are implemented: no velocity sources, no shear-stress sources and no
  Dirichlet sources.
- Absorption power is fixed at 2, which is the only value k-Wave's elastic solvers support.
- Grid spacing must be isotropic.
- No plotting during the run, and no movie output; use `snapshot_steps`.
- With zero shear speed everywhere, MATLAB's elastic solvers can return NaN. Here that case is supported
  and gives the fluid limit of the same scheme.
