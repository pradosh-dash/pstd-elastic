# Benchmarks

`benchmark.py` times the 3D elastic solver on cubic grids (water with a 6 mm bone slab, 'auto' layer) and
appends to `results.json`; `benchmark_kwave.m` times k-Wave's `pstdElastic3D` on the same problems.

```bash
python benchmarks/benchmark.py --device cuda --sizes 40 104 136 168 200 232
matlab -batch "benchmark_kwave([40 104 136 168], 'kwave_results.json')"
```

Grid sizes are chosen so that the padded grids (with the layer) differ: 40 → 64³, 104 → 128³, 120 → 144³,
136 → 162³, 168 → 192³, 200 → 256³.
