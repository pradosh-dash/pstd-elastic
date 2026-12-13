"""Checks that need no reference data: smoothing, layer sizing, the exact fluid reduction, input errors."""

import numpy as np
import pytest

from pstd_elastic import Medium, Sensor, StressSource, cw_ramp, optimal_pml_size, simulate_2d, simulate_3d, smooth

from conftest import load_ref, rel_l2


def test_smooth_matches_kwave():
    d = load_ref("ref_smooth")
    assert np.max(np.abs(smooth(d["a2"]) - d["s2"])) < 1e-12
    assert np.max(np.abs(smooth(d["a3"]) - d["s3"])) < 1e-12


def test_optimal_pml_size_matches_kwave():
    for name, shape in (("ref_2d_plate", (128, 96)), ("ref_3d_shell", (40, 36, 48))):
        assert optimal_pml_size(shape) == tuple(np.atleast_1d(load_ref(name)["pml_size"]))


def test_cw_ramp_matches_kwave_convention():
    f0, dt = 1e6, 1e-8
    r = cw_ramp(f0, dt, 1000, 2)
    n0 = int(np.nonzero(np.arange(1000) * dt >= 2 / f0)[0][0])
    assert r[0] == 0 and r[n0] == pytest.approx(1.0) and np.all(r[n0:] == 1)


def _slab(shape, shear):
    cp = np.full(shape, 1500.0); rho = np.full(shape, 1000.0)
    sl = tuple(slice(n // 3, n // 3 + n // 4) for n in shape)
    cp[sl], rho[sl] = 2800.0, 1850.0
    cs = np.zeros(shape)
    if shear:
        cs[sl] = 1400.0
    return Medium(cp, cs, rho, np.where(cp > 2000, 16.0, 0.5), np.where(cs > 0, 16.0, 0.0))


def test_fluid_reduction_is_exact(device):
    shape, dx, f0 = (24, 20, 32), 3e-4, 5e5
    med = _slab(shape, shear=False)
    dt = 0.1 * dx / 2800
    mask = np.zeros(shape, bool); mask[:, :, 1] = True
    sm = np.zeros(shape, bool); sm[:, :, 20] = True
    src = StressSource.cw(mask, 1e5, f0, ramp_cycles=2)
    sen = Sensor(record_start=150, mask=sm, phasor_frequency=f0)
    fast = simulate_3d(med, dx, dt, 300, src, sen, device=device)
    full = simulate_3d(med, dx, dt, 300, src, sen, device=device, force_full_scheme=True)
    assert rel_l2(full.p_max, fast.p_max) < 1e-5
    assert rel_l2(full.phasor, fast.phasor) < 1e-5


def test_shear_changes_the_field(device):
    shape, dx = (64, 64), 2.5e-4
    mask = np.zeros(shape, bool); mask[16:48, 3] = True
    src = StressSource.cw(mask, 1e5, 5e5)
    a = simulate_2d(_slab(shape, True), dx, 0.1 * dx / 2800, 500, src, device=device)
    b = simulate_2d(_slab(shape, False), dx, 0.1 * dx / 2800, 500, src, device=device)
    assert rel_l2(b.p_max, a.p_max) > 1e-2


def test_snapshots_and_shapes(device):
    shape, dx = (40, 36), 2.5e-4
    mask = np.zeros(shape, bool); mask[10:30, 2] = True
    sm = np.zeros(shape, bool); sm[20, 20] = sm[5, 30] = True
    res = simulate_2d(_slab(shape, True), dx, 0.1 * dx / 2800, 200, StressSource.cw(mask, 1e5, 5e5),
                      Sensor(record_start=100, u_max=True, mask=sm, record_p=True, phasor_frequency=5e5,
                             snapshot_steps=(50, 150)), device=device)
    assert res.p_max.shape == shape and len(res.u_max) == 2
    assert res.p.shape == (2, 100) and res.phasor.shape == (2,)
    assert set(res.snapshots) == {50, 150} and res.snapshots[50]["p"].shape == shape


def test_input_errors():
    med = Medium(np.full((8, 8), 1500.0), 0.0, 1000.0)
    with pytest.raises(ValueError):
        simulate_2d(med, 1e-4, 1e-8, 10, StressSource.cw(np.zeros((8, 8), bool), 1.0, 1e6), device="cpu")
    with pytest.raises(ValueError):
        simulate_3d(med, 1e-4, 1e-8, 10, StressSource.cw(np.ones((8, 8), bool), 1.0, 1e6), device="cpu")


def test_source_maps_equal_per_point_vectors(device):
    shape, dx = (40, 36), 2.5e-4
    mask = np.zeros(shape, bool); mask[8:32, 3] = True
    amp_map = np.zeros(shape); amp_map[:, 3] = np.linspace(0.5, 1.5, shape[0]) * 1e5
    ph_map = np.zeros(shape); ph_map[:, 3] = np.linspace(0, 2, shape[0])
    med = _slab(shape, True)
    dt = 0.1 * dx / 2800
    a = simulate_2d(med, dx, dt, 150, StressSource.cw(mask, amp_map, 5e5, ph_map), device=device)
    b = simulate_2d(med, dx, dt, 150, StressSource.cw(mask, amp_map[mask], 5e5, ph_map[mask], order="C"),
                    device=device)
    assert np.array_equal(a.p_max, b.p_max)
