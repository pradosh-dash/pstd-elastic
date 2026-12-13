"""Energy transmitted through a cortical bone plate against the angle of incidence, fluid against elastic.

    python examples/03_transmission_vs_angle.py --device cuda        # about 2 min on a recent GPU

A steered, Gaussian-apodised continuous wave meets a flat 6.5 mm plate (grid-aligned faces, so no staircase).
The transmitted energy is the sum of p_max^2 over a band behind the plate, relative to the same sum without
the plate. Past the compressional critical angle (32.4 deg) only the elastic plate transmits.
Writes examples/output/transmission_vs_angle.npz.
"""

import argparse
import math
from pathlib import Path

import numpy as np

from pstd_elastic import Medium, Sensor, StressSource, simulate_2d

OUT = Path(__file__).parent / "output"
DX, F0 = 0.25e-3, 0.5e6
NX, NY = 480, 200                         # 120 x 50 mm
C_W, C_P, C_S, RHO_B, ALPHA_B = 1500.0, 2800.0, 1400.0, 1850.0, 16.0
PLATE = (20e-3, 26.5e-3)
BAND = (29e-3, 37e-3)                     # measurement band behind the plate
ANGLES = np.arange(0, 66, 5.0)


def medium(kind):
    y = np.arange(NY) * DX
    bone = np.zeros((NX, NY), bool)
    if kind != "water":
        bone[:, (y >= PLATE[0]) & (y < PLATE[1])] = True
    shear = kind == "elastic"
    return Medium(np.where(bone, C_P, C_W), np.where(bone & shear, C_S, 0.0), np.where(bone, RHO_B, 1000.0),
                  np.where(bone, ALPHA_B, 0.0022), np.where(bone & shear, ALPHA_B, 0.0))


def source(angle):
    x = (np.arange(NX) - NX / 2) * DX
    th = math.radians(angle)
    x0 = -math.tan(th) * (0.5 * (PLATE[0] + PLATE[1]) - 2e-3)      # beam hits the plate at x = 0
    mask = np.zeros((NX, NY), bool)
    on = np.abs(x - x0) < 30e-3
    mask[on, 8] = True
    xs = x[on]
    amp = 1e5 * np.exp(-((xs - x0) ** 2) / (2 * (9e-3) ** 2))
    phase = -2 * math.pi * F0 * xs * math.sin(th) / C_W
    return StressSource.cw(mask, amp, F0, phase)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    dt = 0.1 * DX / C_P
    period = round(1 / (F0 * dt))
    nt = round(math.hypot(NX * DX, NY * DX) / C_W / dt) + 8 * period
    sen = Sensor(record_start=nt - 4 * period)
    y = np.arange(NY) * DX
    band = (y >= BAND[0]) & (y < BAND[1])
    out = {k: [] for k in ("fluid", "elastic")}
    for ang in ANGLES:
        src = source(ang)
        e = {k: float((simulate_2d(medium(k), DX, dt, nt, src, sen, device=a.device).p_max[:, band] ** 2).sum())
             for k in ("water", "fluid", "elastic")}
        for k in out:
            out[k].append(e[k] / e["water"])
        print(f"{ang:4.0f} deg: fluid {out['fluid'][-1]:.3f}  elastic {out['elastic'][-1]:.3f}", flush=True)
    np.savez(OUT / "transmission_vs_angle.npz", angles=ANGLES, fluid=np.array(out["fluid"]),
             elastic=np.array(out["elastic"]), critical=math.degrees(math.asin(C_W / C_P)))


if __name__ == "__main__":
    main()
