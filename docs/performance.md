# Performance

`benchmarks/benchmark.py` times the 3D elastic solver on cubic grids of water with a 6 mm bone slab
(shear and absorption on, `'auto'` layer). `benchmarks/benchmark_kwave.m` times k-Wave's `pstdElastic3D`
on the same problems. The time per step is measured as the difference between a short run and a long run,
so set-up cost is excluded.

![Performance](images/performance.png)

## Time per step

| Padded grid | k-Wave, MATLAB, 14-core Apple M4 Pro | pstd-elastic, RTX 4090 | Speed-up |
|---|---|---|---|
| 64³ | 20.6 ms | 4.3 ms | 5× |
| 128³ | 75.0 ms | 4.6 ms | 16× |
| 162³ | 138 ms | 8.3 ms | 17× |
| 192³ | 259 ms | 15.3 ms | 17× |
| 256³ | 595 ms | 60.1 ms | 10× |
| 432³ | not run | 350 ms | |

- **Small grids:** the GPU is under-used on grids this small, so the gain shrinks.
- **Apple hardware:** the integrated GPU of the Apple M4 Pro runs at about the speed of multi-threaded
  MATLAB on the same chip, and 2–4 times faster than PyTorch on its CPU.

## Memory

Peak memory is about 47 full-grid float32 arrays, including the absorbing layer. The measured peak on the
RTX 4090 follows this closely: 14.9 GiB at 432³.

| Grid with layer | Elastic | Fluid reduction |
|---|---|---|
| 256³ | about 3 GiB | about half |
| 384³ | about 10 GiB | about half |
| 512³ | about 25 GiB | about half |

## Run the benchmark on your hardware

```bash
python benchmarks/benchmark.py --device cuda --sizes 40 104 136 168 200
```

Results are appended to `benchmarks/results.json`. Contributions of results for other GPUs are welcome.
