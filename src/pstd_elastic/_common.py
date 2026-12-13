"""Shared pieces of the 2D and 3D solvers: absorbing layer, unit conversion, smoothing, index helpers."""

from __future__ import annotations

import math

import numpy as np
import torch


def db2neper(alpha, y=2.0):
    """Convert absorption from dB/(MHz^y cm) to Np/((rad/s)^y m), as k-Wave's db2neper."""
    return 100.0 * alpha * (1e-6 / (2 * math.pi)) ** y / (20 * math.log10(math.e))


def get_pml(n, dx, dt, c, size, alpha, staggered):
    """1D absorbing profile for an axis of n points with `size` layer points at each end (k-Wave getPML)."""
    x = np.arange(1, size + 1, dtype=np.float64)
    if staggered:
        left = alpha * (c / dx) * (((x + 0.5) - size - 1) / (0 - size)) ** 4
        right = alpha * (c / dx) * ((x + 0.5) / size) ** 4
    else:
        left = alpha * (c / dx) * ((x - size - 1) / (0 - size)) ** 4
        right = alpha * (c / dx) * (x / size) ** 4
    pml = np.ones(n)
    if size > 0:
        pml[:size] = np.exp(-left * dt / 2)
        pml[n - size:] = np.exp(-right * dt / 2)
    return pml


def _largest_prime_factor(n):
    f, p = 1, 2
    while p * p <= n:
        while n % p == 0:
            f, n = max(f, p), n // p
        p += 1
    return max(f, n) if n > 1 else f


def optimal_pml_size(shape, pml_range=(10, 40)):
    """Per axis, the layer size in pml_range that minimises the largest prime factor of N + 2 * size
    (k-Wave getOptimalPMLSize, for a layer outside the grid)."""
    lo, hi = pml_range
    return tuple(min(range(lo, hi + 1), key=lambda s: (_largest_prime_factor(int(n) + 2 * s), s)) for n in shape)


def resolve_pml_size(pml_size, shape, pml_inside):
    """'auto', an int or a per-axis sequence -> tuple of ints."""
    nd = len(shape)
    if isinstance(pml_size, str):
        if pml_size != "auto":
            raise ValueError("pml_size must be 'auto', an int or a sequence of ints")
        if pml_inside:
            raise ValueError("pml_size='auto' requires pml_inside=False (as in k-Wave)")
        return optimal_pml_size(shape)
    if np.ndim(pml_size) == 0:
        return (int(pml_size),) * nd
    sizes = tuple(int(s) for s in pml_size)
    if len(sizes) != nd:
        raise ValueError(f"pml_size needs {nd} values")
    return sizes


def blackman_rotation_window(shape, device="cpu"):
    """Rotationally symmetric Blackman window as k-Wave getWin(shape, 'Blackman', 'Rotation', true,
    'Symmetric', ~rem(shape, 2)), returned as a float64 tensor of the given shape (2D or 3D)."""
    N = [int(n) + (1 - int(n) % 2) for n in shape]
    L = max(N)
    n = torch.arange(L, dtype=torch.float64, device=device)
    win_lin = 0.42 - 0.5 * torch.cos(2 * math.pi * n / (L - 1)) + 0.08 * torch.cos(4 * math.pi * n / (L - 1))
    radius = (L - 1) / 2
    axes = [torch.linspace(-radius, radius, k, dtype=torch.float64, device=device)[:m] for k, m in zip(N, shape)]
    grids = torch.meshgrid(*axes, indexing="ij")
    r = torch.sqrt(sum(g ** 2 for g in grids))
    pos = torch.clamp(r, max=radius) + radius
    i = torch.clamp(pos.floor().long(), max=L - 2)
    return (win_lin[i] + (pos - i) * (win_lin[i + 1] - win_lin[i])).abs()


def smooth(mat, restore_max=True, device="cpu"):
    """k-Wave smooth(mat, restore_max) for a 2D or 3D array: filtering with a rotationally symmetric
    Blackman window in the spatial-frequency domain. Returns a float64 numpy array."""
    dev = _float64_device(device)
    m = torch.as_tensor(np.ascontiguousarray(mat, np.float64), device=dev)
    w = torch.fft.ifftshift(blackman_rotation_window(m.shape, dev))
    out = torch.fft.ifftn(torch.fft.fftn(m) * w).real
    if restore_max and out.abs().max() > 0:
        out = out * (m.abs().max() / out.abs().max())
    return out.cpu().numpy()


def cfl_time_step(medium, dx, cfl=0.1):
    """Time step dt = cfl * dx / max(compressional speed), the default choice in k-Wave's elastic examples."""
    return cfl * dx / float(np.max(medium.sound_speed_compression))


def _float64_device(device):
    """Medium preparation runs in float64; Apple MPS has no float64, so it falls back to the CPU there."""
    device = torch.device(device)
    return torch.device("cpu") if device.type == "mps" else device


def mask_indices(mask, order="F"):
    """Grid indices (tuple of index arrays) of the True points of mask, in column-major (MATLAB find, 'F')
    or row-major ('C') order."""
    mask = np.asarray(mask, bool)
    if order == "F":
        flat = np.flatnonzero(mask.ravel(order="F"))
        return np.unravel_index(flat, mask.shape, order="F")
    if order == "C":
        return np.nonzero(mask)
    raise ValueError("order must be 'F' or 'C'")


def default_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
