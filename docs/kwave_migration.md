# Coming from k-Wave

`pstd-elastic` keeps k-Wave's conventions, so an elastic k-Wave script translates line by line.

## Side-by-side example

k-Wave (MATLAB):

```matlab
kgrid = kWaveGrid(Nx, dx, Ny, dx);
kgrid.setTime(Nt, dt);
medium.sound_speed_compression = cp;   medium.sound_speed_shear = cs;
medium.density = rho;
medium.alpha_coeff_compression = ap;   medium.alpha_coeff_shear = as;
source.s_mask = mask;
source.sxx = -sig;  source.syy = -sig;
sensor.mask = ones(Nx, Ny);
sensor.record = {'p_max', 'u_max'};
sensor.record_start_index = Nt - 999;
out = pstdElastic2D(kgrid, medium, source, sensor, 'PMLInside', false, 'PMLSize', 'auto', ...
                    'PMLAlpha', 2, 'DataCast', 'single');
```

`pstd-elastic`:

```python
res = simulate_2d(Medium(cp, cs, rho, ap, as_), dx, dt, Nt,
                  StressSource(mask, signal=-sig),
                  Sensor(record_start=Nt - 1000, p_max=True, u_max=True),
                  pml_inside=False, pml_size="auto", pml_alpha=2.0)
p_max, ux_max, uy_max = res.p_max, *res.u_max
```

## Mapping

| k-Wave (MATLAB) | pstd-elastic |
|---|---|
| `medium.sound_speed_compression`, `sound_speed_shear`, `density` | `Medium(sound_speed_compression, sound_speed_shear, density)` |
| `medium.alpha_coeff_compression`, `alpha_coeff_shear` (power 2) | `Medium(..., alpha_coeff_compression, alpha_coeff_shear)` |
| `kWaveGrid(Nx, dx, Ny, dx)`, `kgrid.setTime(Nt, dt)` | `dx`, `dt`, `nt` arguments |
| `source.s_mask`, `source.sxx = source.syy (= source.szz)` | `StressSource(mask, signal)` or `StressSource.cw(...)` |
| `sensor.record = {'p_max', 'u_max'}`, `record_start_index` | `Sensor(p_max=True, u_max=True, record_start=index - 1)` |
| `sensor.mask`, `sensor.record = {'p'}` | `Sensor(mask=..., record_p=True)` |
| `extractAmpPhase` on recorded `p` | `Sensor(mask=..., phasor_frequency=f0, phasor_period_samples=round(1 / (f0 * dt)))` |
| `'PMLInside'`, `'PMLSize'`, `'PMLAlpha'` | `pml_inside`, `pml_size`, `pml_alpha` |
| `'MultiAxialPMLRatio'` | `mpml_ratio` |
| `smooth(mat, true)` | `smooth(mat)` |
| `getOptimalPMLSize(kgrid)` | `optimal_pml_size(shape)` |
| `'DataCast', 'single'` | always single precision |

## Conventions to keep in mind

- **Point order:** source rows and sensor outputs follow column-major (MATLAB `find`) order by default.
  Use `order="C"` for NumPy row-major order.
- **Zero-based indexing:** `record_start` counts from 0, so it equals k-Wave's `record_start_index - 1`.
- **Source scaling:** stress sources are scaled as in k-Wave by `2 dt c / (N dx)`, with `c` the
  compressional speed at each source point. A single shared waveform is scaled with the speed at the
  first source point, as in k-Wave.
- **Arrays:** outputs are on the user grid, not k-Wave's flattened sensor order, when the whole grid is
  recorded.

## Not supported

- Velocity sources, shear-stress sources and Dirichlet stress sources.
- Absorption power other than 2.
- Anisotropic grid spacing, axisymmetric grids and nonlinearity.
- Plotting during the run and movie output; use `Sensor(snapshot_steps=...)` instead.
