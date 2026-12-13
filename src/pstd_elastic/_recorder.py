"""Sensor bookkeeping shared by the 2D and 3D solvers."""

from __future__ import annotations

import math

import numpy as np
import torch

from ._common import mask_indices


class Recorder:
    def __init__(self, sensor, shape_padded, inner, offsets, dt, nt, device, ndim):
        self.s = sensor
        self.inner = inner
        self.dt, self.nt, self.device = dt, nt, device
        self.start = int(sensor.record_start)
        if not 0 <= self.start < nt:
            raise ValueError(f"sensor.record_start must be in [0, {nt})")
        self.n_rec = nt - self.start
        user_shape = tuple(s.stop - s.start for s in inner)
        f32 = torch.float32
        lowest = -torch.finfo(f32).max
        self.p_max = torch.full(user_shape, lowest, dtype=f32, device=device) if sensor.p_max else None
        self.u_max = [torch.full(user_shape, lowest, dtype=f32, device=device) for _ in range(ndim)] \
            if sensor.u_max else None
        self.idx = None
        if sensor.record_p or sensor.phasor_frequency is not None:
            if sensor.mask is None:
                raise ValueError("sensor.record_p and sensor.phasor_frequency need sensor.mask")
            m = np.asarray(sensor.mask, bool)
            if m.shape != user_shape:
                raise ValueError(f"sensor.mask has shape {m.shape}, expected {user_shape}")
            sub = tuple(c + o for c, o in zip(mask_indices(m, sensor.order), offsets))
            self.idx = torch.as_tensor(np.ravel_multi_index(sub, shape_padded), device=device)
        n_pts = 0 if self.idx is None else int(self.idx.numel())
        self.p_series = torch.zeros((n_pts, self.n_rec), dtype=f32, device=device) if sensor.record_p else None
        self.acc = None
        if sensor.phasor_frequency is not None:
            self.acc = torch.zeros(n_pts, dtype=torch.complex64, device=device)
            if sensor.phasor_period_samples:
                self.w = 2 * math.pi / (sensor.phasor_period_samples * dt)
            else:
                self.w = 2 * math.pi * sensor.phasor_frequency
        self.snap_steps = set(int(t) for t in sensor.snapshot_steps)
        self.snapshots = {}

    @property
    def needs_u(self):
        return self.u_max is not None

    def record(self, t, pressure, velocity):
        """pressure() -> full padded p; velocity() -> list of full padded velocity components."""
        snap = t in self.snap_steps
        if t < self.start and not snap:
            return
        p = pressure()
        if snap:
            u = velocity()
            self.snapshots[t] = {"p": self._crop(p), "u": tuple(self._crop(c) for c in u)}
        if t < self.start:
            return
        if self.p_max is not None:
            torch.maximum(self.p_max, p[self.inner], out=self.p_max)
        if self.u_max is not None:
            for m, c in zip(self.u_max, velocity()):
                torch.maximum(m, c[self.inner], out=m)
        if self.idx is not None:
            pv = p.reshape(-1)[self.idx]
            if self.p_series is not None:
                self.p_series[:, t - self.start] = pv
            if self.acc is not None:
                ang = self.w * (t - self.start) * self.dt
                self.acc += pv * complex(math.cos(ang), -math.sin(ang))

    def _crop(self, a):
        return a[self.inner].float().cpu().numpy()

    def outputs(self):
        cpu = lambda a: a.float().cpu().numpy()
        return dict(
            p_max=None if self.p_max is None else cpu(self.p_max),
            u_max=None if self.u_max is None else tuple(cpu(m) for m in self.u_max),
            p=None if self.p_series is None else cpu(self.p_series),
            phasor=None if self.acc is None else (self.acc * (2.0 / self.n_rec)).cpu().numpy(),
            snapshots=self.snapshots,
        )
