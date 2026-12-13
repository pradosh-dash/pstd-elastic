# Examples

The scripts in `examples/` are complete, runnable programs. Each writes its results to `examples/output/`.
Install the extras first with `pip install -e ".[examples]"`.

| Script | What it shows | Run time |
|---|---|---|
| `01_shear_snells_law.py` | A steered tone burst meets a 6.5 mm bone plate at 40°, past the critical angle. As a fluid the plate reflects the burst; as a solid it transmits it by shear. Separates compressional and shear motion. | 10 s per medium on an RTX 4090 |
| `02_transcranial_3d.py` | Focusing through a convex bone shell tilted by 35°, with and without shear in the bone. The geometry can be changed from the command line (`--tilt`, `--depth-mm`, `--nz`, `--focus-mm`). | 61 s elastic, 16 s fluid on an RTX 4090 |
| `03_transmission_vs_angle.py` | Energy transmitted through a flat bone plate against the angle of incidence, fluid against solid. | 2 min on an Apple M4 Pro GPU |

```bash
python examples/01_shear_snells_law.py --device cuda
python examples/02_transcranial_3d.py --device cuda
python examples/03_transmission_vs_angle.py --device cuda
```

## Results

The figure below was made from the outputs of the three examples:

- **a:** the set-up of example 02, with contours of the transmitted field;
- **b:** snapshots from example 01;
- **c:** the angle sweep of example 03;
- **d:** the focal profile of example 02.

![Example results](images/overview.png)

Past the compressional critical angle (32° for cortical bone in water), only the solid plate transmits;
the transmitted energy settles at 35–39%. In the 3D example the focal peak is 46% higher when the bone
supports shear.
