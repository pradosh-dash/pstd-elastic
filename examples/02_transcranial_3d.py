"""Focusing through a tilted, convex bone shell in 3D, past the critical angle, with and without shear.

    python examples/02_transcranial_3d.py --device cuda       # about 2 min on a recent GPU

A 500 kHz focused aperture (spherical phase on the source plane) drives a continuous wave through a 6 mm
cortical shell, convex towards the source (radius 70 mm) and tilted by 35 degrees, so the central ray meets the
bone past the compressional critical angle (32 deg). The elastic run and the fluid run (zero shear speed, which uses the
exact fluid reduction of the solver) share every other input. Writes examples/output/transcranial_3d.npz
with the maximum-pressure volumes and the complex pressure on the focal plane.
"""

import argparse
import math
from pathlib import Path

import numpy as np

from pstd_elastic import Medium, Sensor, StressSource, simulate_3d, smooth

OUT = Path(__file__).parent / "output"
DX, F0 = 0.3e-3, 0.5e6
N = (112, 112, 176)                        # 33.6 x 33.6 x 52.8 mm
FOCUS_Z = 42e-3
TILT, R_CURV, DEPTH = 35.0, 70e-3, 13e-3    # tilt [deg], outer radius of curvature, depth of the outer surface
C_P, C_S, RHO_B, ALPHA_B = 2800.0, 1400.0, 1850.0, 16.0


def configure(tilt=None, depth_mm=None, nz=None, focus_mm=None):
    """Override the default geometry (used by the command-line options)."""
    global TILT, DEPTH, N, FOCUS_Z
    if tilt is not None:
        TILT = tilt
    if depth_mm is not None:
        DEPTH = depth_mm * 1e-3
    if nz is not None:
        N = (N[0], N[1], nz)
    if focus_mm is not None:
        FOCUS_Z = focus_mm * 1e-3


def shell():
    x, y, z = (np.arange(n) * DX for n in N)
    x, y = x - x.mean(), y - y.mean()
    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
    th = math.radians(TILT)                 # tilt about the y axis
    Xr = X * math.cos(th) - (Z - DEPTH) * math.sin(th)
    Zr = X * math.sin(th) + (Z - DEPTH) * math.cos(th)
    R = R_CURV                              # centre of curvature beyond the bone: convex towards the source
    r = np.sqrt(Xr ** 2 + Y ** 2 + (Zr - R) ** 2)
    bone = ((r <= R) & (r > R - 6e-3)).astype(float)
    return np.clip(smooth(bone), 0, 1)      # k-Wave smooth, then clip, as in typical skull pipelines


def medium(frac, shear):
    cp = 1500 + (C_P - 1500) * frac
    rho = 1000 + (RHO_B - 1000) * frac
    cs = C_S * frac if shear else np.zeros_like(frac)
    cs[cs < 0.5 * C_S] = 0.0               # no shear in partial-volume voxels below half the nominal speed
    a_p = 0.0022 + (ALPHA_B - 0.0022) * frac
    a_s = np.where(cs > 0, ALPHA_B, 0.0)
    return Medium(cp, cs, rho, a_p, a_s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default=None)
    ap.add_argument("--tilt", type=float, default=None, help="tilt of the shell [deg] (default 35)")
    ap.add_argument("--depth-mm", type=float, default=None, help="depth of the outer surface on axis [mm]")
    ap.add_argument("--nz", type=int, default=None, help="grid points in depth")
    ap.add_argument("--focus-mm", type=float, default=None, help="focal depth [mm]")
    ap.add_argument("--tag", default="", help="suffix of the output file")
    a = ap.parse_args()
    configure(a.tilt, a.depth_mm, a.nz, a.focus_mm)
    OUT.mkdir(exist_ok=True)
    frac = shell()
    dt = 0.1 * DX / C_P
    period = round(1 / (F0 * dt))
    nt = round(math.hypot(N[0] * DX, N[2] * DX) / 1500 / dt) + 4 * period + 6 * period
    rec = nt - 6 * period

    mask = np.zeros(N, bool)
    mask[:, :, 1] = True
    x = (np.arange(N[0]) - (N[0] - 1) / 2) * DX
    X, Y = np.meshgrid(x, x, indexing="ij")
    path = np.sqrt(X ** 2 + Y ** 2 + FOCUS_Z ** 2)
    phase = (2 * np.pi * F0 * (path - FOCUS_Z) / 1500)                      # focusing law in water
    apod = (np.sqrt(X ** 2 + Y ** 2) < 13e-3).astype(float)
    src = StressSource.cw(mask, 1e5 * apod, F0, phase, order="C")
    fz = int(round(FOCUS_Z / DX))
    plane = np.zeros(N, bool)
    plane[:, :, fz] = True
    out = {"dx": DX, "focus_index": fz, "bone": frac.astype(np.float32), "tilt": TILT}
    for shear in (True, False):
        tag = "elastic" if shear else "fluid"
        res = simulate_3d(medium(frac, shear), DX, dt, nt, src,
                          Sensor(record_start=rec, mask=plane, phasor_frequency=F0, phasor_period_samples=period,
                                 order="C"), device=a.device, progress=1000)
        print(f"{tag}: {nt} steps in {res.elapsed_s:.0f} s")
        out[f"{tag}_p_max"] = res.p_max.astype(np.float32)
        out[f"{tag}_focal"] = res.phasor.reshape(N[0], N[1])
    np.savez_compressed(OUT / f"transcranial_3d{a.tag}.npz", **out)
    e, f = out["elastic_focal"], out["fluid_focal"]
    print(f"focal-plane peak |p|, elastic / fluid: {np.abs(e).max() / np.abs(f).max():.2f}")


if __name__ == "__main__":
    main()
