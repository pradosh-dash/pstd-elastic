"""Inputs of a simulation: medium, stress source and sensor. Names follow k-Wave where possible."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import torch

from ._common import mask_indices


@dataclass
class Medium:
    """Elastic medium on a regular grid (arrays of the grid shape, or scalars).

    sound_speed_compression : compressional speed [m/s]
    sound_speed_shear       : shear speed [m/s]; 0 gives a fluid
    density                 : mass density [kg/m^3]
    alpha_coeff_compression : compressional absorption [dB/(MHz^2 cm)]
    alpha_coeff_shear       : shear absorption [dB/(MHz^2 cm)]

    Absorption follows the Kelvin-Voigt model with a frequency-squared power law, as in k-Wave's elastic
    solvers (alpha_power = 2).
    """

    sound_speed_compression: np.ndarray | float
    sound_speed_shear: np.ndarray | float
    density: np.ndarray | float
    alpha_coeff_compression: np.ndarray | float = 0.0
    alpha_coeff_shear: np.ndarray | float = 0.0

    def arrays(self, shape):
        """The five fields as float64 arrays of the given grid shape."""
        out = []
        for name in ("sound_speed_compression", "sound_speed_shear", "density",
                     "alpha_coeff_compression", "alpha_coeff_shear"):
            a = np.asarray(getattr(self, name), np.float64)
            if a.ndim == 0:
                a = np.full(shape, float(a))
            elif a.shape != tuple(shape):
                raise ValueError(f"medium.{name} has shape {a.shape}, expected {tuple(shape)} or a scalar")
            out.append(np.ascontiguousarray(a))
        return out

    @property
    def shape(self):
        for name in ("sound_speed_compression", "sound_speed_shear", "density",
                     "alpha_coeff_compression", "alpha_coeff_shear"):
            a = np.asarray(getattr(self, name))
            if a.ndim > 0:
                return a.shape
        raise ValueError("at least one medium property must be an array to define the grid")


@dataclass
class StressSource:
    """Additive normal-stress source, sxx = syy (= szz in 3D), as k-Wave's source.s_mask with
    source.sxx = source.syy (= source.szz).

    Give either an explicit waveform `signal` (the stress value, shape (Nt_s,) shared by all points or
    (n_points, Nt_s); time steps past Nt_s get no source), or a continuous wave through `StressSource.cw`.
    Per-point rows follow the order of the source points given by `order` ('F': column-major, as MATLAB
    find, the k-Wave convention; 'C': row-major).
    """

    mask: np.ndarray
    signal: np.ndarray | None = None
    amplitude: np.ndarray | float | None = None
    frequency: float | None = None
    phase: np.ndarray | float = 0.0
    ramp_cycles: float = 4.0
    order: str = "F"

    @classmethod
    def cw(cls, mask, amplitude, frequency, phase=0.0, ramp_cycles=4.0, order="F"):
        """Continuous-wave source equal to source.sxx = -amplitude * sin(2 pi f t + phase) * ramp, i.e. a
        compressive drive of pressure amplitude `amplitude` [Pa], with a raised-cosine ramp over the first
        `ramp_cycles` periods. amplitude and phase are scalars, per-point arrays (in `order`) or maps of the
        grid shape."""
        return cls(mask=np.asarray(mask, bool), amplitude=amplitude, frequency=float(frequency), phase=phase,
                   ramp_cycles=ramp_cycles, order=order)

    @property
    def is_cw(self):
        return self.signal is None

    def indices(self):
        return mask_indices(self.mask, self.order)

    def _per_point(self, v, n_points):
        """Scalar, per-point vector, or a map of the grid shape (sampled at the source points)."""
        v = np.asarray(v, np.float64)
        if v.shape == np.shape(self.mask) and v.ndim > 1:
            v = v[self.indices()]
        return np.broadcast_to(v.ravel() if v.ndim else v, (n_points,)).copy()

    def stepper(self, n_points, dt, nt, device, dtype=torch.float32):
        """Return f(t) -> stress values at the source points for step t (before k-Wave's source scaling),
        or None when the source is off at that step."""
        if self.is_cw:
            if self.amplitude is None or self.frequency is None:
                raise ValueError("a CW source needs amplitude and frequency")
            amp = torch.as_tensor(self._per_point(self.amplitude, n_points), dtype=dtype, device=device)
            ph = torch.as_tensor(self._per_point(self.phase, n_points), dtype=dtype, device=device)
            ramp = cw_ramp(self.frequency, dt, nt, self.ramp_cycles)
            f0 = self.frequency

            def step(t):
                return -amp * torch.sin(2 * math.pi * f0 * t * dt + ph) * float(ramp[t])
            return step

        sig = np.asarray(self.signal, np.float64)
        if sig.ndim == 1:
            sig = sig[None, :]
        if sig.shape[0] not in (1, n_points):
            raise ValueError(f"source.signal needs 1 or {n_points} rows, got {sig.shape[0]}")
        sig_t = torch.as_tensor(sig, dtype=dtype, device=device)
        n_sig = sig.shape[1]

        def step(t):
            if t >= n_sig:
                return None
            return sig_t[:, t]
        return step


def cw_ramp(f0, dt, nt, ramp_cycles):
    """Raised-cosine ramp over the first ramp_cycles periods (k-Wave createCWSignals convention)."""
    t_array = np.arange(nt) * dt
    ramp = np.ones(nt)
    hit = np.nonzero(t_array >= ramp_cycles / f0)[0]
    if ramp_cycles > 0 and hit.size and hit[0] > 0:
        n0 = int(hit[0])
        ramp[: n0 + 1] = 0.5 * (1 - np.cos(np.pi * np.arange(n0 + 1) / n0))
    return ramp


@dataclass
class Sensor:
    """What to record. All outputs cover steps t >= record_start (0-based).

    p_max     : maximum pressure over the whole grid
    u_max     : maximum of each particle-velocity component over the whole grid
    mask      : points for the per-point outputs below (order given by `order`, 'F' as k-Wave)
    record_p  : pressure time series at the mask points, shape (n_points, Nt - record_start)
    phasor_frequency : complex pressure amplitude at this frequency at the mask points, from a running DFT,
                normalised so a steady signal A sin(w t + phi) gives A e^{i(phi - pi/2)} relative to
                record_start (the bin and phase that k-Wave's extractAmpPhase reports when the record window
                is a whole number of periods); set phasor_period_samples to use that exact bin
    snapshot_steps : steps at which to store the full pressure and velocity fields
    """

    record_start: int = 0
    p_max: bool = True
    u_max: bool = False
    mask: np.ndarray | None = None
    record_p: bool = False
    phasor_frequency: float | None = None
    phasor_period_samples: int | None = None
    snapshot_steps: tuple = field(default_factory=tuple)
    order: str = "F"


@dataclass
class Result:
    """Simulation output. Arrays are numpy, cropped to the user grid (the layer is excluded when it lies
    outside the grid)."""

    p_max: np.ndarray | None = None
    u_max: tuple | None = None
    p: np.ndarray | None = None
    phasor: np.ndarray | None = None
    snapshots: dict = field(default_factory=dict)
    dt: float = 0.0
    nt: int = 0
    pml_size: tuple = ()
    elapsed_s: float = 0.0
    peak_memory_gib: float | None = None

    @property
    def amplitude(self):
        return None if self.phasor is None else np.abs(self.phasor)

    @property
    def phase(self):
        return None if self.phasor is None else np.angle(self.phasor)
