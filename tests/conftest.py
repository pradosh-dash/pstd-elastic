from pathlib import Path

import numpy as np
import pytest
import scipy.io as sio

from pstd_elastic import Medium

DATA = Path(__file__).parent / "data"


def load_ref(name):
    return sio.loadmat(DATA / f"{name}.mat", squeeze_me=True, struct_as_record=False)


def medium_from(m):
    return Medium(m.cp, m.cs, m.rho, m.ap, m.as_ if hasattr(m, "as_") else getattr(m, "as"))


def corr(a, b):
    return float(np.corrcoef(np.ravel(a), np.ravel(b))[0, 1])


def rel_l2(ref, x):
    return float(np.linalg.norm(np.ravel(x) - np.ravel(ref)) / np.linalg.norm(np.ravel(ref)))


@pytest.fixture(scope="session")
def device():
    return "cpu"
