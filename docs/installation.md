# Installation

## Requirements

- Python 3.9 or later
- PyTorch 2.0 or later, built for your hardware (CUDA, MPS or CPU)
- NumPy

## Install

Install PyTorch first, following the instructions at [pytorch.org](https://pytorch.org) for your platform.
Then install `pstd-elastic`:

```bash
pip install pstd-elastic
```

Or install from source:

```bash
git clone https://github.com/pradosh-dash/pstd-elastic
cd pstd-elastic
pip install -e .
```

## Optional extras

| Extra | Installs | For |
|---|---|---|
| `test` | pytest, SciPy | the test suite (`pytest`) |
| `examples` | matplotlib, SciPy | the scripts in `examples/` |
| `docs` | MkDocs, Material theme | building this documentation (`mkdocs serve`) |

```bash
pip install -e ".[test,examples]"
```

## Check the installation

```bash
python -c "import pstd_elastic, torch; print(pstd_elastic.__version__, torch.cuda.is_available())"
pytest          # compares the solvers with stored k-Wave outputs, about 4 min on a laptop CPU
```

## Choosing a device

- **Default:** `simulate_2d` and `simulate_3d` pick CUDA, then MPS, then the CPU.
- **Override:** pass `device="cuda"`, `"cuda:1"`, `"mps"` or `"cpu"`.
- **Apple silicon:** MPS has no double precision, so medium preparation runs on the CPU and the time
  loop on the GPU.
