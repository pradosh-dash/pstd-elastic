"""2D solver against k-Wave 1.3 pstdElastic2D (MATLAB), references from validation/matlab/make_references.m."""

import numpy as np
import pytest

from pstd_elastic import Sensor, StressSource, simulate_2d

from conftest import corr, load_ref, medium_from, rel_l2


@pytest.fixture(scope="module")
def plate():
    return load_ref("ref_2d_plate")


def test_plate_cw_maxima(plate, device):
    d = plate
    src = StressSource.cw(d["smask"] > 0, d["amp"], d["f0"], d["phase"], ramp_cycles=4)
    res = simulate_2d(medium_from(d["m"]), d["dx"], d["dt"], int(d["Nt"]), src,
                      Sensor(record_start=int(d["rec_start"]) - 1, u_max=True), device=device)
    assert res.pml_size == tuple(np.atleast_1d(d["pml_size"]))
    for ref, x in ((d["p_max"], res.p_max), (d["ux_max"], res.u_max[0]), (d["uy_max"], res.u_max[1])):
        assert corr(ref, x) > 0.999999
        assert rel_l2(ref, x) < 1e-4


def test_plate_time_series(plate, device):
    d = plate
    src = StressSource.cw(d["smask"] > 0, d["amp"], d["f0"], d["phase"], ramp_cycles=4)
    res = simulate_2d(medium_from(d["m"]), d["dx"], d["dt"], int(d["Nt"]), src,
                      Sensor(p_max=False, mask=d["pts"] > 0, record_p=True), device=device)
    assert res.p.shape == d["p_series"].shape
    assert rel_l2(d["p_series"], res.p) < 1e-4


def test_burst_pml_inside_per_point_signals(device):
    d = load_ref("ref_2d_burst_inside")
    src = StressSource(mask=d["smask"] > 0, signal=d["sig"])
    res = simulate_2d(medium_from(d["m"]), d["dx"], d["dt"], int(d["Nt"]), src,
                      Sensor(mask=d["pts"] > 0, record_p=True), pml_size=16, pml_inside=True, device=device)
    assert rel_l2(d["p_series"], res.p) < 1e-4
    assert corr(d["p_max"], res.p_max) > 0.999999
    assert rel_l2(d["p_max"], res.p_max) < 1e-4
