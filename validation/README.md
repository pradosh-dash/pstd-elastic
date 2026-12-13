# Validation against k-Wave

`matlab/make_references.m` runs four cases with k-Wave 1.3 in MATLAB and writes their inputs and outputs to
`tests/data`:

| File | Case |
|---|---|
| `ref_smooth.mat` | `smooth(mat, true)` of random 2D and 3D arrays |
| `ref_2d_plate.mat` | 6 mm cortical plate tilted 25°, steered CW line source, 'auto' layer outside the grid; `p_max`, `u_max`, `p` at six points |
| `ref_2d_burst_inside.mat` | smoothed heterogeneous medium with a shear inclusion, per-point delayed tone bursts, 16-point layer inside the grid; `p` at five points, `p_max` |
| `ref_3d_shell.mat` | smoothed curved bone shell, plane CW source, 'auto' layer outside; `p_max`, `u_max`; shared tone burst with `p` at four points |

```bash
cd validation/matlab
KWAVE_PATH=/path/to/k-Wave matlab -batch "make_references('../../tests/data')"    # about 3 min
cd ../.. && python scripts/validation_report.py cuda                               # metrics on any device
```

`report_mps.json` holds the metrics on an Apple M4 Pro GPU.
