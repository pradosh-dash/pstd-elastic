"""3D elastic solver: a PyTorch implementation of the scheme of k-Wave's pstdElastic3D (k-Wave 1.3).

Memory layout: the absorbing-layer factors of each field are kept as three 1D profiles and applied in
place, and derivatives are formed one at a time, so the elastic path needs about 47 full-grid float32
arrays at peak. With zero shear speed everywhere the scheme reduces exactly to a fluid path with one
stress split per axis (6 field arrays and 9 FFT pairs per step instead of 24 and 27).
"""

from __future__ import annotations

import math
import time

import numpy as np
import torch

from ._common import _float64_device, db2neper, default_device, get_pml, resolve_pml_size
from ._recorder import Recorder
from .model import Medium, Result, Sensor, StressSource


def _sg_mean(a, axis):
    """Value at the staggered point +dx/2 along axis (linear); the last plane keeps the original value."""
    out = a.clone()
    n = a.shape[axis]
    out.narrow(axis, 0, n - 1).copy_(0.5 * (a.narrow(axis, 0, n - 1) + a.narrow(axis, 1, n - 1)))
    return out


def _harmonic_sg(m, axes):
    """Harmonic mean at the staggered point +dx/2 along both axes; 0 where any neighbour is 0 (fluid)."""
    inv = 1.0 / m
    a, b = axes
    na, nb = m.shape[a] - 1, m.shape[b] - 1
    sl = lambda t, ia, ib: t.narrow(a, ia, na).narrow(b, ib, nb)
    q = 0.25 * (sl(inv, 0, 0) + sl(inv, 1, 0) + sl(inv, 0, 1) + sl(inv, 1, 1))
    out = m.clone()
    sl(out, 0, 0).copy_(1.0 / q)
    return out


def simulate_3d(medium: Medium, dx: float, dt: float, nt: int, source: StressSource, sensor: Sensor | None = None,
                *, pml_size="auto", pml_alpha=2.0, mpml_ratio=0.1, pml_inside=False, device=None,
                progress=0, force_full_scheme=False) -> Result:
    """Run a 3D elastic simulation on an (Nx, Ny, Nz) grid with spacing dx [m], time step dt [s] and nt
    steps. Same scheme and conventions as simulate_2d, following k-Wave's pstdElastic3D; pressure is
    p = -(sxx + syy + szz) / 3. When the shear speed is zero everywhere the exact fluid reduction is used
    unless force_full_scheme=True.
    """
    if np.ndim(dx) != 0:
        raise ValueError("only isotropic grids (scalar dx) are supported")
    device = torch.device(device) if device is not None else default_device()
    prep = _float64_device(device)
    sensor = sensor if sensor is not None else Sensor()
    t_start = time.time()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    say = lambda msg: progress and print(f"  {msg} ({time.time() - t_start:.0f} s)", flush=True)

    shape0 = tuple(medium.shape)
    if len(shape0) != 3:
        raise ValueError("simulate_3d needs a 3D medium")
    P = resolve_pml_size(pml_size, shape0, pml_inside)
    pw = (0, 0, 0) if pml_inside else P
    f64, f32, c64 = torch.float64, torch.float32, torch.complex64

    def pad(a):
        t = torch.as_tensor(a, device=prep)[None, None]
        if any(pw):
            t = torch.nn.functional.pad(t, (pw[2], pw[2], pw[1], pw[1], pw[0], pw[0]), mode="replicate")
        return t[0, 0]

    cp, cs, rho, alpha_p, alpha_s = (pad(a) for a in medium.arrays(shape0))
    N = tuple(cp.shape)
    T = lambda a: a.to(device=device, dtype=f32).contiguous()

    mu = cs ** 2 * rho
    lam = cp ** 2 * rho - 2 * mu
    eta = 2 * rho * cs ** 3 * db2neper(alpha_s)
    chi = 2 * rho * cp ** 3 * db2neper(alpha_p) - 2 * eta
    kv = bool((alpha_p > 0).any() or (alpha_s > 0).any())
    rx, ry, rz = (T(dt / _sg_mean(rho, k)) for k in range(3))
    fluid = (not bool((cs > 0).any())) and not force_full_scheme
    lamT = T(dt * lam)
    l2m = lamT if fluid else T(dt * (2 * mu + lam))
    mu_xy = mu_xz = mu_yz = eta_xy = eta_xz = eta_yz = chiT = e2c = None
    if not fluid:
        mu_xy, mu_xz, mu_yz = (T(dt * _harmonic_sg(mu, ax)) for ax in ((0, 1), (0, 2), (1, 2)))
    if kv:
        chiT = T(dt * chi)
        e2c = chiT if fluid else T(dt * (2 * eta + chi))
        if not fluid:
            eta_xy, eta_xz, eta_yz = (T(dt * _harmonic_sg(eta, ax)) for ax in ((0, 1), (0, 2), (1, 2)))
    c_ref = float(cp.max())
    del mu, lam, eta, chi, rho, cs, alpha_p, alpha_s
    say("medium prepared")

    def prof(axis, stag, ratio):
        v = get_pml(N[axis], dx, dt, c_ref, P[axis], ratio * pml_alpha, stag)
        shape = [1, 1, 1]
        shape[axis] = -1
        return torch.as_tensor(v.reshape(shape), dtype=f32, device=device)

    p_ = {(a, s, m): prof(a, s, mpml_ratio if m else 1.0) for a in range(3) for s in (False, True) for m in (0, 1)}
    # three 1D profiles (axis, staggered, multi-axial) per split field, as in pstdElastic3D
    A = lambda *k: (p_[k[0]], p_[k[1]], p_[k[2]])
    X, Y, Z = 0, 1, 2
    A_ux = [A((Z, 0, 1), (Y, 0, 1), (X, 1, 0)), A((X, 1, 1), (Z, 0, 1), (Y, 0, 0)), A((Y, 0, 1), (X, 1, 1), (Z, 0, 0))]
    A_uy = [A((Z, 0, 1), (Y, 1, 1), (X, 0, 0)), A((X, 0, 1), (Z, 0, 1), (Y, 1, 0)), A((Y, 1, 1), (X, 0, 1), (Z, 0, 0))]
    A_uz = [A((Z, 1, 1), (Y, 0, 1), (X, 0, 0)), A((X, 0, 1), (Z, 1, 1), (Y, 0, 0)), A((Y, 0, 1), (X, 0, 1), (Z, 1, 0))]
    A_s = [A((Z, 0, 1), (Y, 0, 1), (X, 0, 0)), A((X, 0, 1), (Z, 0, 1), (Y, 0, 0)), A((Y, 0, 1), (X, 0, 1), (Z, 0, 0))]
    A_sxy = [A((Z, 0, 1), (Y, 1, 1), (X, 1, 0)), A((Z, 0, 1), (X, 1, 1), (Y, 1, 0))]
    A_sxz = [A((Y, 0, 1), (Z, 1, 1), (X, 1, 0)), A((Y, 0, 1), (X, 1, 1), (Z, 1, 0))]
    A_syz = [A((X, 0, 1), (Z, 1, 1), (Y, 1, 0)), A((X, 0, 1), (Y, 1, 1), (Z, 1, 0))]

    def kops(axis):
        k = 2 * np.pi * np.fft.rfftfreq(N[axis], dx)
        shape = [1, 1, 1]
        shape[axis] = -1
        mk = lambda v: torch.as_tensor(v.reshape(shape), dtype=c64, device=device)
        return mk(1j * k * np.exp(1j * k * dx / 2)), mk(1j * k * np.exp(-1j * k * dx / 2))

    (kxp, kxn), (kyp, kyn), (kzp, kzn) = kops(0), kops(1), kops(2)
    D = lambda f, op, ax: torch.fft.irfft(op * torch.fft.rfft(f, dim=ax), n=N[ax], dim=ax)

    # source: k-Wave scaling 2 dt c0 / (N dx) with c0 the compressional speed at each source point
    src_sub = tuple(c + o for c, o in zip(source.indices(), pw))
    n_src = len(src_sub[0])
    if n_src == 0:
        raise ValueError("source.mask has no points")
    flat = torch.as_tensor(np.ravel_multi_index(src_sub, N), device=device)
    c0 = cp[tuple(torch.as_tensor(c, device=prep) for c in src_sub)].cpu().numpy()
    if not source.is_cw and np.ndim(source.signal) == 1:
        c0 = np.full(n_src, c0[0])            # one shared waveform is scaled once, as in k-Wave
    scale = torch.as_tensor(2 * dt * c0 / (3 * dx), dtype=f32, device=device)
    src_step = source.stepper(n_src, dt, nt, device)
    del cp

    inner = tuple(slice(o, o + n) for o, n in zip(pw, shape0))
    rec = Recorder(sensor, N, inner, pw, dt, nt, device, ndim=3)

    zeros = lambda: torch.zeros(N, dtype=f32, device=device)
    if fluid:
        u_, s_ = [zeros() for _ in range(3)], [zeros() for _ in range(3)]
    else:
        ux, uy, uz = [zeros() for _ in range(3)], [zeros() for _ in range(3)], [zeros() for _ in range(3)]
        sxx, syy, szz = [zeros() for _ in range(3)], [zeros() for _ in range(3)], [zeros() for _ in range(3)]
        sxy, sxz, syz = [zeros(), zeros()], [zeros(), zeros()], [zeros(), zeros()]
    say("fields allocated")

    def upd(f, a, *terms):
        """f <- a * (a * f + sum(c * d)) in place, a = product of three 1D profiles."""
        for q in a:
            f.mul_(q)
        for c, d in terms:
            f.addcmul_(c, d)
        for q in a:
            f.mul_(q)

    inv_dt = 1.0 / dt

    def finish_step(t, stress_fields, pressure, velocity):
        s = src_step(t)
        if s is not None:
            s = s * scale
            for f in stress_fields:
                f.view(-1).index_add_(0, flat, s)
        rec.record(t, pressure, velocity)
        if t % 500 == 0:
            if not torch.isfinite(stress_fields[0]).all():
                raise FloatingPointError(f"non-finite field at step {t}; reduce dt (the explicit Kelvin-Voigt "
                                         "term limits the stable time step on fine grids)")
            if progress and t % progress == 0:
                say(f"step {t}/{nt}")

    if fluid:
        # mu = eta = 0: shear stresses stay zero, so do the velocity splits they drive, and sxx, syy, szz get
        # identical updates and sources; one stress split per axis (s_[k] = sxx_k = syy_k = szz_k), p = -sum(s_)
        for t in range(nt):
            S = sum(s_)
            d = [D(S, kxp, 0), D(S, kyp, 1), D(S, kzp, 2)]
            del S
            for k, (a, r) in enumerate(((A_ux[0], rx), (A_uy[1], ry), (A_uz[2], rz))):
                upd(u_[k], a, (r, d[k]))
                if kv:
                    d[k].mul_(r).mul_(inv_dt)
            for k, op in enumerate((kxn, kyn, kzn)):
                du = D(u_[k], op, k)
                if kv:
                    upd(s_[k], A_s[k], (lamT, du), (chiT, D(d[k], op, k)))
                else:
                    upd(s_[k], A_s[k], (lamT, du))
                del du
            del d
            finish_step(t, s_, lambda: -sum(s_), lambda: tuple(u_))
    else:
        for t in range(nt):
            # velocities; each stress derivative also feeds the Kelvin-Voigt acceleration (div sigma) / rho
            S = sum(sxx); d = D(S, kxp, 0); del S
            upd(ux[0], A_ux[0], (rx, d)); ax_ = d if kv else None; del d
            S = sum(syy); d = D(S, kyp, 1); del S
            upd(uy[1], A_uy[1], (ry, d)); ay_ = d if kv else None; del d
            S = sum(szz); d = D(S, kzp, 2); del S
            upd(uz[2], A_uz[2], (rz, d)); az_ = d if kv else None; del d
            S = sxy[0] + sxy[1]
            d = D(S, kyn, 1); upd(ux[1], A_ux[1], (rx, d))
            if kv: ax_.add_(d)
            d = D(S, kxn, 0); upd(uy[0], A_uy[0], (ry, d))
            if kv: ay_.add_(d)
            S = sxz[0] + sxz[1]
            d = D(S, kzn, 2); upd(ux[2], A_ux[2], (rx, d))
            if kv: ax_.add_(d)
            d = D(S, kxn, 0); upd(uz[0], A_uz[0], (rz, d))
            if kv: az_.add_(d)
            S = syz[0] + syz[1]
            d = D(S, kzn, 2); upd(uy[2], A_uy[2], (ry, d))
            if kv: ay_.add_(d)
            d = D(S, kyn, 1); upd(uz[1], A_uz[1], (rz, d))
            if kv: az_.add_(d)
            del S, d
            if kv:
                ax_.mul_(rx).mul_(inv_dt); ay_.mul_(ry).mul_(inv_dt); az_.mul_(rz).mul_(inv_dt)

            # stresses, one velocity derivative (and its Kelvin-Voigt partner) at a time
            Ux, Uy, Uz = sum(ux), sum(uy), sum(uz)
            for k, (U, op, acc) in enumerate(((Ux, kxn, ax_), (Uy, kyn, ay_), (Uz, kzn, az_))):
                du = D(U, op, k)
                dd = D(acc, op, k) if kv else None
                for j, f in enumerate((sxx, syy, szz)):
                    c, e = (l2m, e2c) if j == k else (lamT, chiT)
                    upd(f[k], A_s[k], (c, du), *(((e, dd),) if kv else ()))
                del du, dd
            for f, a, i, U, op, ax, acc, mu_, eta_ in (
                    (sxy, A_sxy, 0, Uy, kxp, 0, ay_, mu_xy, eta_xy),
                    (sxy, A_sxy, 1, Ux, kyp, 1, ax_, mu_xy, eta_xy),
                    (sxz, A_sxz, 0, Uz, kxp, 0, az_, mu_xz, eta_xz),
                    (sxz, A_sxz, 1, Ux, kzp, 2, ax_, mu_xz, eta_xz),
                    (syz, A_syz, 0, Uz, kyp, 1, az_, mu_yz, eta_yz),
                    (syz, A_syz, 1, Uy, kzp, 2, ay_, mu_yz, eta_yz)):
                du = D(U, op, ax)
                if kv:
                    dd = D(acc, op, ax); upd(f[i], a[i], (mu_, du), (eta_, dd)); del dd
                else:
                    upd(f[i], a[i], (mu_, du))
                del du
            del Ux, Uy, Uz, ax_, ay_, az_

            finish_step(t, sxx + syy + szz, lambda: -(sum(sxx) + sum(syy) + sum(szz)) / 3,
                        lambda: (sum(ux), sum(uy), sum(uz)))

    out = rec.outputs()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    mem = torch.cuda.max_memory_allocated(device) / 2 ** 30 if device.type == "cuda" else None
    return Result(**out, dt=dt, nt=nt, pml_size=P, elapsed_s=time.time() - t_start, peak_memory_gib=mem)
