"""2D elastic solver: a PyTorch implementation of the scheme of k-Wave's pstdElastic2D (k-Wave 1.3)."""

from __future__ import annotations

import math
import time

import numpy as np
import torch

from ._common import db2neper, default_device, get_pml, resolve_pml_size
from ._recorder import Recorder
from .model import Medium, Result, Sensor, StressSource


def _sg_mean(a, axis):
    """Value at the staggered point +dx/2 along axis (linear); the last plane keeps the original value."""
    out = a.copy()
    sl0 = [slice(None)] * a.ndim
    sl1 = [slice(None)] * a.ndim
    sl0[axis], sl1[axis] = slice(0, -1), slice(1, None)
    out[tuple(sl0)] = 0.5 * (a[tuple(sl0)] + a[tuple(sl1)])
    return out


def _harmonic_sg(m):
    """Harmonic mean at the (+dx/2, +dy/2) staggered point; 0 where any neighbour is 0 (fluid)."""
    with np.errstate(divide="ignore"):
        inv = 1.0 / m
    out = m.copy()
    q = 0.25 * (inv[:-1, :-1] + inv[1:, :-1] + inv[:-1, 1:] + inv[1:, 1:])
    with np.errstate(divide="ignore"):
        out[:-1, :-1] = 1.0 / q
    return out


def simulate_2d(medium: Medium, dx: float, dt: float, nt: int, source: StressSource, sensor: Sensor | None = None,
                *, pml_size="auto", pml_alpha=2.0, mpml_ratio=0.1, pml_inside=False, device=None,
                progress=0) -> Result:
    """Run a 2D elastic simulation on an (Nx, Ny) grid with spacing dx [m], time step dt [s] and nt steps.

    The scheme follows k-Wave's pstdElastic2D: staggered-grid pseudospectral derivatives, split-field
    perfectly matched layer with the multi-axial layer (ratio mpml_ratio), Kelvin-Voigt absorption, and
    additive stress sources scaled as in k-Wave. With pml_inside=False (default) the layer lies outside
    the grid and the medium is extended by edge replication, as k-Wave does with 'PMLInside', false.
    Pressure is p = -(sxx + syy) / 2.
    """
    if np.ndim(dx) != 0:
        raise ValueError("only isotropic grids (scalar dx) are supported")
    device = torch.device(device) if device is not None else default_device()
    sensor = sensor if sensor is not None else Sensor()
    t_start = time.time()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    shape0 = tuple(medium.shape)
    if len(shape0) != 2:
        raise ValueError("simulate_2d needs a 2D medium")
    P = resolve_pml_size(pml_size, shape0, pml_inside)
    pad_w = [(0, 0)] * 2 if pml_inside else [(p, p) for p in P]
    cp, cs, rho, alpha_p, alpha_s = (np.pad(a, pad_w, mode="edge") for a in medium.arrays(shape0))
    nx, ny = cp.shape

    mu = cs ** 2 * rho
    lam = cp ** 2 * rho - 2 * mu
    eta = 2 * rho * cs ** 3 * db2neper(alpha_s)
    chi = 2 * rho * cp ** 3 * db2neper(alpha_p) - 2 * eta
    rho_sgx_inv = 1.0 / _sg_mean(rho, 0)
    rho_sgy_inv = 1.0 / _sg_mean(rho, 1)
    mu_sg = _harmonic_sg(mu)
    eta_sg = _harmonic_sg(eta)
    kv = bool((alpha_p > 0).any() or (alpha_s > 0).any())

    c_ref = cp.max()
    px = lambda st, a: get_pml(nx, dx, dt, c_ref, P[0], a, st)[:, None]
    py = lambda st, a: get_pml(ny, dx, dt, c_ref, P[1], a, st)[None, :]
    pml_x, pml_x_sgx, pml_y, pml_y_sgy = px(False, pml_alpha), px(True, pml_alpha), py(False, pml_alpha), py(True, pml_alpha)
    ma = mpml_ratio * pml_alpha
    mpml_x, mpml_x_sgx, mpml_y, mpml_y_sgy = px(False, ma), px(True, ma), py(False, ma), py(True, ma)

    dtype, cdt = torch.float32, torch.complex64
    T = lambda a: torch.as_tensor(np.asarray(a, np.float32), device=device)

    def kops(n, axis):
        k = 2 * np.pi * np.fft.rfftfreq(n, dx)
        pos = 1j * k * np.exp(1j * k * dx / 2)
        neg = 1j * k * np.exp(-1j * k * dx / 2)
        shape = (-1, 1) if axis == 0 else (1, -1)
        return (torch.as_tensor(pos.reshape(shape), dtype=cdt, device=device),
                torch.as_tensor(neg.reshape(shape), dtype=cdt, device=device))

    kx_pos, kx_neg = kops(nx, 0)
    ky_pos, ky_neg = kops(ny, 1)
    dX = lambda f, op: torch.fft.irfft(op * torch.fft.rfft(f, dim=0), n=nx, dim=0)
    dY = lambda f, op: torch.fft.irfft(op * torch.fft.rfft(f, dim=1), n=ny, dim=1)

    # layer products used in the updates, applied as A * (A * f + dt * rhs)
    A_ux_x = T(mpml_y * pml_x_sgx); A_ux_y = T(mpml_x_sgx * pml_y)
    A_uy_x = T(mpml_y_sgy * pml_x); A_uy_y = T(mpml_x * pml_y_sgy)
    A_s_x = T(mpml_y * pml_x); A_s_y = T(mpml_x * pml_y)
    A_sxy_x = T(mpml_y_sgy * pml_x_sgx); A_sxy_y = T(mpml_x_sgx * pml_y_sgy)
    rx, ry = T(dt * rho_sgx_inv), T(dt * rho_sgy_inv)
    l2m, lamT, muT = T(dt * (2 * mu + lam)), T(dt * lam), T(dt * mu_sg)
    e2c, chiT, etaT = T(dt * (2 * eta + chi)), T(dt * chi), T(dt * eta_sg)
    rho_x_inv, rho_y_inv = T(rho_sgx_inv), T(rho_sgy_inv)

    # source: k-Wave scaling 2 dt c0 / (N dx) with c0 the compressional speed at each source point
    offs = (0, 0) if pml_inside else P
    src_sub = tuple(c + o for c, o in zip(source.indices(), offs))
    n_src = len(src_sub[0])
    if n_src == 0:
        raise ValueError("source.mask has no points")
    flat = torch.as_tensor(np.ravel_multi_index(src_sub, (nx, ny)), device=device)
    c0 = cp[src_sub]
    if not source.is_cw and np.ndim(source.signal) == 1:
        c0 = np.full(n_src, c0[0])            # one shared waveform is scaled once, as in k-Wave
    scale = T(2 * dt * c0 / (2 * dx))
    src_step = source.stepper(n_src, dt, nt, device)

    inner = tuple(slice(o, o + n) for o, n in zip(offs, shape0))
    rec = Recorder(sensor, (nx, ny), inner, offs, dt, nt, device, ndim=2)

    Z = lambda: torch.zeros((nx, ny), dtype=dtype, device=device)
    ux_x, ux_y, uy_x, uy_y = Z(), Z(), Z(), Z()
    sxx_x, sxx_y, syy_x, syy_y, sxy_x, sxy_y = Z(), Z(), Z(), Z(), Z(), Z()

    for t in range(nt):
        sxx, syy, sxy = sxx_x + sxx_y, syy_x + syy_y, sxy_x + sxy_y
        dsxxdx, dsyydy = dX(sxx, kx_pos), dY(syy, ky_pos)
        dsxydx, dsxydy = dX(sxy, kx_neg), dY(sxy, ky_neg)
        ux_x = A_ux_x * (A_ux_x * ux_x + rx * dsxxdx)
        ux_y = A_ux_y * (A_ux_y * ux_y + rx * dsxydy)
        uy_x = A_uy_x * (A_uy_x * uy_x + ry * dsxydx)
        uy_y = A_uy_y * (A_uy_y * uy_y + ry * dsyydy)
        ux, uy = ux_x + ux_y, uy_x + uy_y
        duxdx, duxdy = dX(ux, kx_neg), dY(ux, ky_pos)
        duydx, duydy = dX(uy, kx_pos), dY(uy, ky_neg)
        if kv:
            ax_ = (dsxxdx + dsxydy) * rho_x_inv
            ay_ = (dsyydy + dsxydx) * rho_y_inv
            dduxdxdt, dduydydt = dX(ax_, kx_neg), dY(ay_, ky_neg)
            dduxdydt, dduydxdt = dY(ax_, ky_pos), dX(ay_, kx_pos)
            sxx_x = A_s_x * (A_s_x * sxx_x + l2m * duxdx + e2c * dduxdxdt)
            sxx_y = A_s_y * (A_s_y * sxx_y + lamT * duydy + chiT * dduydydt)
            syy_x = A_s_x * (A_s_x * syy_x + lamT * duxdx + chiT * dduxdxdt)
            syy_y = A_s_y * (A_s_y * syy_y + l2m * duydy + e2c * dduydydt)
            sxy_x = A_sxy_x * (A_sxy_x * sxy_x + muT * duydx + etaT * dduydxdt)
            sxy_y = A_sxy_y * (A_sxy_y * sxy_y + muT * duxdy + etaT * dduxdydt)
        else:
            sxx_x = A_s_x * (A_s_x * sxx_x + l2m * duxdx)
            sxx_y = A_s_y * (A_s_y * sxx_y + lamT * duydy)
            syy_x = A_s_x * (A_s_x * syy_x + lamT * duxdx)
            syy_y = A_s_y * (A_s_y * syy_y + l2m * duydy)
            sxy_x = A_sxy_x * (A_sxy_x * sxy_x + muT * duydx)
            sxy_y = A_sxy_y * (A_sxy_y * sxy_y + muT * duxdy)

        s = src_step(t)
        if s is not None:
            s = s * scale
            for f in (sxx_x, sxx_y, syy_x, syy_y):
                f.view(-1).index_add_(0, flat, s)

        rec.record(t, lambda: -(sxx_x + sxx_y + syy_x + syy_y) / 2, lambda: (ux_x + ux_y, uy_x + uy_y))
        if t % 1000 == 0 and not torch.isfinite(sxx_x).all():
            raise FloatingPointError(f"non-finite field at step {t}; reduce dt (the explicit Kelvin-Voigt term "
                                     "limits the stable time step on fine grids)")
        if progress and t % progress == 0:
            print(f"  step {t}/{nt}", flush=True)

    out = rec.outputs()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    mem = torch.cuda.max_memory_allocated(device) / 2 ** 30 if device.type == "cuda" else None
    return Result(**out, dt=dt, nt=nt, pml_size=P, elapsed_s=time.time() - t_start, peak_memory_gib=mem)
