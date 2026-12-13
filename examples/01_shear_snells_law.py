"""Mode conversion at a bone plate: a steered tone burst meets a 6.5 mm cortical plate past the compressional
critical angle. With shear the plate transmits a converted shear wave; as a fluid it reflects almost all.

    python examples/01_shear_snells_law.py --device cuda      # about 10 s on a recent GPU

Writes examples/output/snells_law.npz (fields at three times for both media) and snells_law.png.
"""

import argparse
import math
from pathlib import Path

import numpy as np

from pstd_elastic import Medium, Sensor, StressSource, simulate_2d

OUT = Path(__file__).parent / "output"

# grid and materials (cortical bone as in the transcranial benchmark of Aubry et al. 2022)
DX, F0 = 0.2e-3, 0.5e6
NX, NY = 320, 260                       # 64 x 52 mm
C_W, RHO_W = 1500.0, 1000.0
C_P, C_S, RHO_B, ALPHA_B = 2800.0, 1400.0, 1850.0, 4.0 / 0.25   # dB/(MHz^2 cm): 4 dB/cm at 0.5 MHz
PLATE = (24e-3, 30.5e-3)                # plate depth range (y)
ANGLE = 40.0                            # incidence [deg]; critical angle asin(1500/2800) = 32.4 deg


def build(shear):
    y = np.arange(NY) * DX
    bone = np.zeros((NX, NY), bool)
    bone[:, (y >= PLATE[0]) & (y < PLATE[1])] = True
    cp = np.where(bone, C_P, C_W)
    cs = np.where(bone, C_S if shear else 0.0, 0.0)
    rho = np.where(bone, RHO_B, RHO_W)
    a_p = np.where(bone, ALPHA_B, 0.0022)
    a_s = np.where(bone, ALPHA_B, 0.0) if shear else np.zeros_like(a_p)
    return Medium(cp, cs, rho, a_p, a_s), bone


def source(dt, nt):
    """Line source at y = 2 mm, steered to ANGLE, Gaussian apodised, 3-cycle Hann-windowed burst."""
    x = (np.arange(NX) - NX / 2) * DX
    mask = np.zeros((NX, NY), bool)
    on = (x > -31e-3) & (x < 7e-3)
    mask[on, 10] = True
    xs = x[on]
    delay = (xs - xs.min()) * math.sin(math.radians(ANGLE)) / C_W
    apod = np.exp(-(xs + 13e-3) ** 2 / (2 * (6e-3) ** 2))   # beam centred at x = -13 mm
    t = np.arange(nt) * dt
    n_cyc = 3
    tau = t[None, :] - delay[:, None]
    win = np.where((tau >= 0) & (tau <= n_cyc / F0), 0.5 * (1 - np.cos(2 * np.pi * F0 * tau / n_cyc)), 0.0)
    burst = 2e5 * apod[:, None] * win * np.sin(2 * np.pi * F0 * tau)
    # rows follow column-major (k-Wave) order of the mask; with one source row this is x order
    return StressSource(mask=mask, signal=-burst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    dt = 0.1 * DX / C_P
    times_us = (24.0, 31.0, 41.0)
    steps = tuple(int(round(t * 1e-6 / dt)) for t in times_us)
    nt = max(steps) + 1
    out = {"times_us": np.array(times_us), "dx": DX}
    for shear in (True, False):
        med, bone = build(shear)
        res = simulate_2d(med, DX, dt, nt, source(dt, nt), Sensor(p_max=True, record_start=0, snapshot_steps=steps),
                          device=a.device)
        tag = "elastic" if shear else "fluid"
        print(f"{tag}: {nt} steps in {res.elapsed_s:.1f} s")
        for k, s in enumerate(steps):
            snap = res.snapshots[s]
            ux, uy = snap["u"]
            out[f"{tag}_p_{k}"] = snap["p"]
            # compressional and shear parts of the motion: divergence and curl of the particle velocity
            out[f"{tag}_div_{k}"] = np.gradient(ux, DX, axis=0) + np.gradient(uy, DX, axis=1)
            out[f"{tag}_curl_{k}"] = np.gradient(uy, DX, axis=0) - np.gradient(ux, DX, axis=1)
        out[f"{tag}_p_max"] = res.p_max
        out["bone"] = bone
    np.savez_compressed(OUT / "snells_law.npz", **out)
    try:
        plot(out)
    except ImportError:
        print("matplotlib not installed; skipped the figure")


def plot(d):
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(2, 3, figsize=(10, 6.2), constrained_layout=True)
    ext = [-NX / 2 * DX * 1e3, NX / 2 * DX * 1e3, NY * DX * 1e3, 0]
    for r, tag in enumerate(("fluid", "elastic")):
        for k in range(3):
            ax = axs[r, k]
            p = d[f"{tag}_p_{k}"].T
            v = 0.5 * np.abs(p).max()
            ax.imshow(p, cmap="RdBu_r", vmin=-v, vmax=v, extent=ext)
            ax.axhspan(PLATE[0] * 1e3, PLATE[1] * 1e3, color="0.5", alpha=0.15, lw=0)
            ax.set_title(f"{tag}, t = {d['times_us'][k]:.0f} µs", fontsize=9)
            ax.set_xlabel("x [mm]"); ax.set_ylabel("y [mm]")
    fig.savefig(OUT / "snells_law.png", dpi=150)
    print(f"saved {OUT / 'snells_law.png'}")


if __name__ == "__main__":
    main()
