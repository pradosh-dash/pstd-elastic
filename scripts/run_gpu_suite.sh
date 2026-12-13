#!/usr/bin/env bash
# Full run on a CUDA machine: install, tests, k-Wave comparison, benchmarks and examples.
#   bash scripts/run_gpu_suite.sh > gpu_run.log 2>&1
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python3}
$PY -m pip install -q --break-system-packages -e ".[test,examples]" 2>/dev/null || $PY -m pip install -q -e ".[test,examples]"
nvidia-smi --query-gpu=name,memory.total --format=csv
$PY -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
echo "=== tests (CPU)"; $PY -m pytest -q 2>&1 | tail -3
echo "=== validation (CUDA)"; $PY scripts/validation_report.py cuda
echo "=== benchmark"; $PY benchmarks/benchmark.py --device cuda --sizes 40 104 120 136 168 200 232 280
echo "=== examples"; $PY examples/01_shear_snells_law.py --device cuda; $PY examples/02_transcranial_3d.py --device cuda | grep -v "step "
echo "=== large 3D run (480^3 class grid, 400 steps)"
$PY - <<'PYEOF'
import sys, torch; sys.path.insert(0, "benchmarks")
from benchmark import problem
from pstd_elastic import Sensor, simulate_3d
free = torch.cuda.mem_get_info()[0] / 2**30
n = 448 if free > 30 else 384 if free > 18 else 320
med, dx, dt, src = problem(n)
r = simulate_3d(med, dx, dt, 400, src, Sensor(record_start=0), device="cuda")
print(f"large: {n}^3, layer {r.pml_size}, 400 steps {r.elapsed_s:.0f} s, peak {r.peak_memory_gib:.1f} GiB")
PYEOF
echo "=== done"
