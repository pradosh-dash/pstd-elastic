"""Run every k-Wave reference case and print agreement metrics (used for the validation table)."""

import json
import sys
import time
from pathlib import Path

import numpy as np
import scipy.io as sio

from pstd_elastic import Medium, Sensor, StressSource, simulate_2d, simulate_3d

DATA = Path(__file__).resolve().parents[1] / "tests" / "data"
dev = sys.argv[1] if len(sys.argv) > 1 else "cpu"
L = lambda n: sio.loadmat(DATA / f"{n}.mat", squeeze_me=True, struct_as_record=False)
M = lambda m: Medium(m.cp, m.cs, m.rho, m.ap, getattr(m, "as"))
corr = lambda a, b: float(np.corrcoef(np.ravel(a), np.ravel(b))[0, 1])
rel = lambda r, x: float(np.linalg.norm(np.ravel(x) - np.ravel(r)) / np.linalg.norm(np.ravel(r)))
out = {}


def report(name, ref, x, t):
    out[name] = dict(corr=corr(ref, x), rel_l2=rel(ref, x), max_abs_rel=float(np.max(np.abs(x - ref)) / np.max(np.abs(ref))),
                     seconds=t)
    print(f"{name:28s} corr {out[name]['corr']:.7f}  rel L2 {out[name]['rel_l2']:.2e}  ({t:.1f} s)", flush=True)


d = L("ref_2d_plate")
src = StressSource.cw(d["smask"] > 0, d["amp"], d["f0"], d["phase"])
r = simulate_2d(M(d["m"]), d["dx"], d["dt"], int(d["Nt"]), src, Sensor(record_start=int(d["rec_start"]) - 1, u_max=True), device=dev)
report("2d_plate p_max", d["p_max"], r.p_max, r.elapsed_s); report("2d_plate ux_max", d["ux_max"], r.u_max[0], r.elapsed_s)
r2 = simulate_2d(M(d["m"]), d["dx"], d["dt"], int(d["Nt"]), src, Sensor(p_max=False, mask=d["pts"] > 0, record_p=True), device=dev)
report("2d_plate p(t)", d["p_series"], r2.p, r2.elapsed_s)
np.savez_compressed(Path(__file__).resolve().parents[1] / "validation" / "last_2d_plate.npz", p_max=r.p_max, p=r2.p)

d = L("ref_2d_burst_inside")
r = simulate_2d(M(d["m"]), d["dx"], d["dt"], int(d["Nt"]), StressSource(d["smask"] > 0, signal=d["sig"]),
                Sensor(mask=d["pts"] > 0, record_p=True), pml_size=16, pml_inside=True, device=dev)
report("2d_burst p(t)", d["p_series"], r.p, r.elapsed_s); report("2d_burst p_max", d["p_max"], r.p_max, r.elapsed_s)

d = L("ref_3d_shell")
r = simulate_3d(M(d["m"]), d["dx"], d["dt"], int(d["Nt"]), StressSource.cw(d["smask"] > 0, d["amp"], d["f0"]),
                Sensor(record_start=int(d["rec_start"]) - 1, u_max=True), device=dev)
report("3d_shell p_max", d["p_max"], r.p_max, r.elapsed_s); report("3d_shell uz_max", d["uz_max"], r.u_max[2], r.elapsed_s)
out["3d_shell matlab_s"] = float(d["t_run"])
r2 = simulate_3d(M(d["m"]), d["dx"], d["dt"], int(d["Nt"]), StressSource(d["smask"] > 0, signal=d["burst"]),
                 Sensor(p_max=False, mask=d["pts"] > 0, record_p=True), device=dev)
report("3d_shell p(t) shared burst", d["p_series"], r2.p, r2.elapsed_s)
np.savez_compressed(Path(__file__).resolve().parents[1] / "validation" / "last_3d_shell.npz", p_max=r.p_max, uz_max=r.u_max[2], p=r2.p)
json.dump(out, open(Path(__file__).resolve().parents[1] / "validation" / f"report_{dev}.json", "w"), indent=1)
