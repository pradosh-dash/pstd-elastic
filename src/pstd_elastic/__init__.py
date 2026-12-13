"""pstd-elastic: GPU elastic wave simulation with the k-Wave pseudospectral scheme, in PyTorch.

    from pstd_elastic import Medium, StressSource, Sensor, simulate_2d, simulate_3d
"""

from ._common import cfl_time_step, optimal_pml_size, smooth
from .elastic2d import simulate_2d
from .elastic3d import simulate_3d
from .model import Medium, Result, Sensor, StressSource, cw_ramp

__version__ = "0.1.0"

__all__ = [
    "Medium", "StressSource", "Sensor", "Result",
    "simulate_2d", "simulate_3d",
    "smooth", "cfl_time_step", "optimal_pml_size", "cw_ramp",
    "__version__",
]
