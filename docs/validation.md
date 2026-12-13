# Validation against k-Wave

The solvers are checked against k-Wave 1.3 (MATLAB) with reference cases that cover the main code paths.
`validation/matlab/make_references.m` generates the cases and stores their inputs and k-Wave outputs in
`tests/data`. The test suite rebuilds each simulation from the stored inputs and compares.

## Reference cases

| Case | Covers |
|---|---|
| `ref_smooth` | `smooth(mat, true)` of random 2D and 3D arrays |
| `ref_2d_plate` | 6 mm cortical plate tilted by 25°, steered continuous wave, `'auto'` layer outside the grid; `p_max`, `u_max`, pressure at six points |
| `ref_2d_burst_inside` | smoothed heterogeneous medium with a shear inclusion, per-point delayed tone bursts, 16-point layer inside the grid |
| `ref_3d_shell` | smoothed curved bone shell, plane continuous wave, `'auto'` layer outside; `p_max`, `u_max`; shared tone burst with pressure at four points |

## Agreement

| Case | Field | Relative L2, Apple M4 Pro GPU | Relative L2, RTX 4090 |
|---|---|---|---|
| 2D plate | max pressure | 1.5 × 10⁻⁶ | 1.2 × 10⁻⁶ |
| | max particle velocity | 1.7 × 10⁻⁶ | 1.4 × 10⁻⁶ |
| | pressure time series | 3.1 × 10⁻⁶ | 2.2 × 10⁻⁶ |
| 2D inclusion | pressure time series | 2.1 × 10⁻⁶ | 6.5 × 10⁻⁷ |
| | max pressure | 7.2 × 10⁻⁷ | 3.6 × 10⁻⁷ |
| 3D shell | max pressure | 8.2 × 10⁻⁷ | 6.6 × 10⁻⁷ |
| | max particle velocity | 1.0 × 10⁻⁶ | 8.2 × 10⁻⁷ |
| | pressure time series (shared burst) | 2.2 × 10⁻⁶ | 1.1 × 10⁻⁶ |

All correlations are 1.000000. `smooth` and `optimal_pml_size` match k-Wave exactly. The differences are
at the level of float32 round-off; the tests require relative L2 below 10⁻⁴.

![Validation](images/validation.png)

## Reproducing

```bash
pytest                                              # CPU, about 4 min
python scripts/validation_report.py cuda            # metrics on any device, written to validation/
```

To regenerate the references, install MATLAB and k-Wave 1.3, then:

```bash
cd validation/matlab
KWAVE_PATH=/path/to/k-Wave matlab -batch "make_references('../../tests/data')"
```
