"""Seconds per time step of the 3D elastic solver for cubic grids, on a chosen device.

    python benchmarks/benchmark.py --device cuda --sizes 64 96 128 192 256

The medium is water with a 6 mm bone slab (shear and absorption on), layer outside the grid with the
k-Wave 'auto' size. The time per step is the difference of a short and a long run divided by the extra
steps, so set-up cost is excluded. Results are appended to benchmarks/results.json.
"""

import argparse
import json
import platform
from pathlib import Path

import numpy as np
import torch

from pstd_elastic import Medium, Sensor, StressSource, simulate_3d


def problem(n, dx=3e-4):
    shape = (n, n, n)
    cp = np.full(shape, 1500.0); cs = np.zeros(shape); rho = np.full(shape, 1000.0)
    ap = np.full(shape, 0.0022); a_s = np.zeros(shape)
    z0 = n // 3; z1 = z0 + max(2, int(round(6e-3 / dx)))
    cp[:, :, z0:z1], cs[:, :, z0:z1], rho[:, :, z0:z1] = 2800.0, 1400.0, 1850.0
    ap[:, :, z0:z1], a_s[:, :, z0:z1] = 16.0, 16.0
    mask = np.zeros(shape, bool); mask[:, :, 1] = True
    return Medium(cp, cs, rho, ap, a_s), dx, 0.1 * dx / 2800, StressSource.cw(mask, 1e5, 5e5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--sizes", type=int, nargs="+", default=[48, 64, 96, 128])
    ap.add_argument("--steps", type=int, nargs=2, default=[20, 120])
    ap.add_argument("--label", default=None)
    a = ap.parse_args()
    label = a.label or (torch.cuda.get_device_name() if a.device == "cuda" else f"{platform.processor() or platform.machine()} {a.device}")
    rows = []
    for n in a.sizes:
        med, dx, dt, src = problem(n)
        sen = Sensor(record_start=0)
        simulate_3d(med, dx, dt, 5, src, sen, device=a.device)                     # warm-up
        t = [simulate_3d(med, dx, dt, k, src, sen, device=a.device) for k in a.steps]
        per_step = (t[1].elapsed_s - t[0].elapsed_s) / (a.steps[1] - a.steps[0])
        npad = int(np.prod([n + 2 * p for p in t[1].pml_size]))
        rows.append(dict(n=n, grid_points_with_pml=npad, s_per_step=per_step, device=a.device, label=label,
                         peak_memory_gib=t[1].peak_memory_gib))
        print(f"{n}^3 (with layer {npad / 1e6:.2f} M points): {per_step * 1e3:.1f} ms/step", flush=True)
    out = Path(__file__).parent / "results.json"
    old = json.loads(out.read_text()) if out.exists() else []
    out.write_text(json.dumps(old + rows, indent=1))


if __name__ == "__main__":
    main()
