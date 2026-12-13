"""3D solver against k-Wave 1.3 pstdElastic3D (MATLAB), references from validation/matlab/make_references.m."""

import numpy as np
import pytest

from pstd_elastic import Sensor, StressSource, simulate_3d

from conftest import corr, load_ref, medium_from, rel_l2


@pytest.fixture(scope="module")
def shell():
    return load_ref("ref_3d_shell")


def test_shell_cw_maxima(shell, device):
    d = shell
    src = StressSource.cw(d["smask"] > 0, d["amp"], d["f0"], ramp_cycles=4)
    res = simulate_3d(medium_from(d["m"]), d["dx"], d["dt"], int(d["Nt"]), src,
                      Sensor(record_start=int(d["rec_start"]) - 1, u_max=True), device=device)
    assert res.pml_size == tuple(np.atleast_1d(d["pml_size"]))
    for ref, x in ((d["p_max"], res.p_max), (d["ux_max"], res.u_max[0]), (d["uz_max"], res.u_max[2])):
        assert corr(ref, x) > 0.999999
        assert rel_l2(ref, x) < 1e-4


def test_shell_shared_waveform(shell, device):
    d = shell
    src = StressSource(mask=d["smask"] > 0, signal=d["burst"])
    res = simulate_3d(medium_from(d["m"]), d["dx"], d["dt"], int(d["Nt"]), src,
                      Sensor(p_max=False, mask=d["pts"] > 0, record_p=True), device=device)
    assert rel_l2(d["p_series"], res.p) < 1e-4
