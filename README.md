<p align="center">
  <img src="docs/images/overview.png" width="860" alt="Elastic wave physics in bone computed with pstd-elastic">
</p>

# pstd-elastic

**GPU elastic wave simulation in PyTorch, with the pseudospectral scheme of k-Wave's `pstdElastic2D` and `pstdElastic3D`.**

[![tests](https://github.com/pradosh-dash/pstd-elastic/actions/workflows/tests.yml/badge.svg)](https://github.com/pradosh-dash/pstd-elastic/actions/workflows/tests.yml)
[![License: LGPL v3](https://img.shields.io/badge/License-LGPL_v3-blue.svg)](COPYING.LESSER)
![Python](https://img.shields.io/badge/python-3.9%2B-blue)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25148637.svg)](https://doi.org/10.5281/zenodo.25148637)
[![DOI](https://zenodo.org/badge/github/1494795043.svg)](https://doi.org/10.5281/zenodo.25148637)

`pstd-elastic` simulates compressional and shear waves in heterogeneous solids and fluids on NVIDIA GPUs
(CUDA), Apple silicon (MPS) or the CPU. It implements the numerical model of the
[k-Wave](http://www.k-wave.org) elastic solvers:

- staggered-grid Fourier pseudospectral derivatives;
- a split-field perfectly matched layer with the multi-axial layer;
- Kelvin–Voigt absorption.

It keeps k-Wave's conventions, so a k-Wave elastic set-up carries over directly and gives the same answer to
single-precision round-off.

- **Matches k-Wave 1.3.** Relative L2 difference of about 10⁻⁶ against MATLAB k-Wave in every reference
  case, checked in continuous integration.
- **Fast on GPUs.** On an RTX 4090 it runs 16–17× faster than k-Wave in MATLAB on a 14-core CPU (128³–192³ grids).
- **Fits large grids.** A low-memory 3D path uses about 47 full-grid float32 arrays (25 GiB at 480³).
- **Exact fluid reduction.** With zero shear speed the solver drops to 6 field arrays and 9 FFT pairs per
  step, so matched fluid and elastic references come from one code.
- **Pure Python.** NumPy and PyTorch are the only dependencies: no compilation, no MATLAB licence.

## Documentation

Full documentation is in [`docs/`](docs/index.md):

- [installation](docs/installation.md) and [getting started](docs/getting_started.md);
- the [user guide](docs/user_guide.md) and [API reference](docs/api.md);
- [coming from k-Wave](docs/kwave_migration.md);
- [examples](docs/examples.md), [validation](docs/validation.md) and [performance](docs/performance.md).

To browse it as a website, run `pip install -e ".[docs]"` and then `mkdocs serve`.

## Installation

```bash
pip install pstd-elastic                 # once released on PyPI
# or from source
git clone https://github.com/pradosh-dash/pstd-elastic && cd pstd-elastic
pip install -e ".[examples]"
```

Install the PyTorch build for your hardware first (see [pytorch.org](https://pytorch.org)).

## Quick start

```python
import numpy as np
from pstd_elastic import Medium, StressSource, Sensor, simulate_2d, cfl_time_step

nx, ny, dx = 256, 200, 0.2e-3                       # 51.2 x 40 mm grid, 0.2 mm spacing
bone = np.zeros((nx, ny), bool); bone[:, 90:122] = True       # 6.4 mm cortical plate

medium = Medium(
    sound_speed_compression=np.where(bone, 2800.0, 1500.0),   # m/s
    sound_speed_shear=np.where(bone, 1400.0, 0.0),            # m/s
    density=np.where(bone, 1850.0, 1000.0),                   # kg/m^3
    alpha_coeff_compression=np.where(bone, 16.0, 0.0022),     # dB/(MHz^2 cm)
    alpha_coeff_shear=np.where(bone, 16.0, 0.0),
)
mask = np.zeros((nx, ny), bool); mask[60:200, 10] = True
source = StressSource.cw(mask, amplitude=1e5, frequency=0.5e6)    # 100 kPa continuous wave

dt = cfl_time_step(medium, dx, cfl=0.1)
nt = 6000
result = simulate_2d(medium, dx, dt, nt, source,
                     Sensor(record_start=nt - 1000, u_max=True))   # record the last 1000 steps
print(result.p_max.shape, f"{result.elapsed_s:.1f} s")
```

`simulate_3d` takes the same arguments with 3D arrays.

## From k-Wave to pstd-elastic

| k-Wave (MATLAB) | pstd-elastic |
|---|---|
| `medium.sound_speed_compression`, `sound_speed_shear`, `density` | `Medium(sound_speed_compression, sound_speed_shear, density)` |
| `medium.alpha_coeff_compression`, `alpha_coeff_shear` (power 2) | `Medium(..., alpha_coeff_compression, alpha_coeff_shear)` |
| `kWaveGrid(Nx, dx, Ny, dx)`, `kgrid.setTime(Nt, dt)` | `dx`, `dt`, `nt` arguments |
| `source.s_mask`, `source.sxx = source.syy (= source.szz)` | `StressSource(mask, signal)` or `StressSource.cw(...)` |
| `sensor.record = {'p_max', 'u_max'}`, `record_start_index` | `Sensor(p_max=True, u_max=True, record_start=index - 1)` |
| `sensor.mask`, `sensor.record = {'p'}` | `Sensor(mask=..., record_p=True)` |
| `extractAmpPhase` on recorded `p` | `Sensor(mask=..., phasor_frequency=f0)` |
| `'PMLInside', false, 'PMLSize', 'auto'` (or a size) | `pml_inside=False, pml_size="auto"` (default) |
| `'PMLAlpha', 2`, `'MultiAxialPMLRatio', 0.1` | `pml_alpha=2.0, mpml_ratio=0.1` (default) |
| `smooth(mat, true)`, `getOptimalPMLSize` | `smooth(mat)`, `optimal_pml_size(shape)` |
| `'DataCast', 'single'` | always single precision |

Source rows and sensor outputs follow k-Wave's column-major point order by default (`order="F"`); pass
`order="C"` for NumPy row-major order. See the [k-Wave migration guide](docs/kwave_migration.md) for details.

## Validation

`validation/matlab/make_references.m` builds the reference cases with k-Wave 1.3 and stores their inputs
and outputs in `tests/data`. The test suite rebuilds every case and compares:

| Case | Field | Correlation | Relative L2 |
|---|---|---|---|
| 2D tilted plate, steered CW, layer outside | max pressure | 1.000000 | 1.5 × 10⁻⁶ |
| | max particle velocity | 1.000000 | 1.7 × 10⁻⁶ |
| | pressure time series | 1.000000 | 3.1 × 10⁻⁶ |
| 2D shear inclusion, per-point tone bursts, layer inside | pressure time series | 1.000000 | 2.1 × 10⁻⁶ |
| | max pressure | 1.000000 | 7.2 × 10⁻⁷ |
| 3D curved bone shell, plane CW | max pressure | 1.000000 | 8.2 × 10⁻⁷ |
| | max particle velocity | 1.000000 | 1.0 × 10⁻⁶ |
| 3D curved bone shell, shared tone burst | pressure time series | 1.000000 | 2.2 × 10⁻⁶ |

`smooth` and `optimal_pml_size` match k-Wave exactly. The figures are from an Apple M4 Pro GPU
(`python scripts/validation_report.py mps`); on an RTX 4090 they range from 3.6 × 10⁻⁷ to 2.2 × 10⁻⁶ (`validation/report_cuda.json`). The tests run on the CPU and require relative L2 below 10⁻⁴.

## Performance

<p align="center"><img src="docs/images/performance.png" width="820" alt="Performance"></p>

Time per step on the same 3D water–bone problems (`benchmarks/`). k-Wave 1.3 runs in MATLAB on a 14-core
Apple M4 Pro; `pstd-elastic` runs on an RTX 4090:

| Padded grid | k-Wave, MATLAB (CPU) | pstd-elastic, RTX 4090 | Speed-up |
|---|---|---|---|
| 64³ | 20.6 ms | 4.3 ms | 5× |
| 128³ | 75.0 ms | 4.6 ms | 16× |
| 162³ | 138 ms | 8.3 ms | 17× |
| 192³ | 259 ms | 15.3 ms | 17× |
| 256³ | 595 ms | 60.1 ms | 10× |
| 432³ | not run | 350 ms (14.9 GiB) | |

- **Memory.** Peak memory follows the 47-array model, so a 24 GB card holds grids up to about 500³.
- **Full transcranial runs.** A 240³ skull simulation with plane recording took 637 s on an RTX 4090,
  against 13 455 s in MATLAB. A 480³ elastic simulation at 125 µm took 3.0 h on a 32 GB card.
- **Other hardware.** Run `python benchmarks/benchmark.py --device cuda` to measure yours, and please
  share the results.

## Examples

| Script | What it shows | Time on a recent GPU |
|---|---|---|
| [`examples/01_shear_snells_law.py`](examples/01_shear_snells_law.py) | Tone burst past the critical angle of a bone plate; fluid against elastic; P/S separation | 10 s per medium (RTX 4090) |
| [`examples/03_transmission_vs_angle.py`](examples/03_transmission_vs_angle.py) | Transmitted energy through a bone plate against incidence angle, fluid against elastic | 2 min (Apple M4 Pro GPU) |
| [`examples/02_transcranial_3d.py`](examples/02_transcranial_3d.py) | Focusing through a convex bone shell tilted 35°, past the critical angle on axis; elastic against fluid | 61 s elastic, 16 s fluid (RTX 4090) |

## Tests

```bash
pip install -e ".[test]"
pytest                      # about 4 min on a laptop CPU
```

To regenerate the references, install MATLAB and k-Wave 1.3 and run
`matlab -batch "make_references('../../tests/data')"` in `validation/matlab` with `KWAVE_PATH` set.

## Scope and limitations

- **Covered:** additive normal-stress sources (k-Wave `sxx = syy (= szz)`), Kelvin–Voigt absorption with
  power 2, isotropic grid spacing, and the outputs listed above.
- **Not yet covered:** velocity sources, shear-stress sources, nonlinearity, axisymmetric grids and
  anisotropic spacing. Contributions are welcome.
- **Time step on fine grids:** the Kelvin–Voigt term is explicit, so its stable time step scales with dx².
  Fine grids with strong absorption may need a CFL number below 0.1.
- **No gradients:** fields are updated in place to save memory, so the solvers do not support automatic
  differentiation.

## Citing

If you use `pstd-elastic` in your work, please cite it:

> P. P. Dash, *pstd-elastic: GPU elastic wave simulation with the k-Wave pseudospectral scheme*,
> version 0.1.0, Zenodo, 2026. https://doi.org/10.5281/zenodo.25148638

```bibtex
@software{Dash_pstd_elastic,
  author  = {Dash, Pradosh P.},
  title   = {{pstd-elastic}: {GPU} elastic wave simulation with the {k-Wave} pseudospectral scheme},
  version = {0.1.0},
  year    = {2026},
  publisher = {Zenodo},
  doi     = {10.5281/zenodo.25148638},
  url     = {https://doi.org/10.5281/zenodo.25148638}
}
```

The DOI above always points to the latest release; the DOI of a specific version is listed on
[Zenodo](https://doi.org/10.5281/zenodo.25148637) (version 0.1.0: 10.5281/zenodo.25148638). GitHub's
**Cite this repository** button (from [CITATION.cff](CITATION.cff)) gives the same entry in other
formats. Because `pstd-elastic` implements the k-Wave elastic model, please also cite:

> B. E. Treeby, J. Jaros, D. Rohrbach and B. T. Cox, "Modelling elastic wave propagation using the k-Wave
> MATLAB Toolbox," *IEEE International Ultrasonics Symposium*, 146–149, 2014. doi:10.1109/ULTSYM.2014.0037

## License and acknowledgement

`pstd-elastic` implements the numerical model of the k-Wave toolbox (Bradley Treeby, Ben Cox and
co-workers), which is distributed under the GNU LGPL. `pstd-elastic` is released under the same terms,
the GNU Lesser General Public License v3 or later ([COPYING.LESSER](COPYING.LESSER), [COPYING](COPYING)).
k-Wave is not affiliated with this project.
