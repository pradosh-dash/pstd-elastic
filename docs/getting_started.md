# Getting started

This page runs a 2D simulation of a continuous wave crossing a bone plate, then the same problem in 3D.

## A first 2D simulation

```python
import numpy as np
from pstd_elastic import Medium, StressSource, Sensor, simulate_2d, cfl_time_step

nx, ny, dx = 256, 200, 0.2e-3                       # 51.2 x 40 mm, 0.2 mm spacing
bone = np.zeros((nx, ny), bool)
bone[:, 90:122] = True                              # 6.4 mm cortical plate

medium = Medium(
    sound_speed_compression=np.where(bone, 2800.0, 1500.0),   # m/s
    sound_speed_shear=np.where(bone, 1400.0, 0.0),            # m/s, zero in water
    density=np.where(bone, 1850.0, 1000.0),                   # kg/m^3
    alpha_coeff_compression=np.where(bone, 16.0, 0.0022),     # dB/(MHz^2 cm)
    alpha_coeff_shear=np.where(bone, 16.0, 0.0),
)

mask = np.zeros((nx, ny), bool)
mask[60:200, 10] = True                             # line source
source = StressSource.cw(mask, amplitude=1e5, frequency=0.5e6)

dt = cfl_time_step(medium, dx, cfl=0.1)
nt = 6000
result = simulate_2d(medium, dx, dt, nt, source,
                     Sensor(record_start=nt - 1000, u_max=True))

print(result.p_max.shape, f"{result.elapsed_s:.1f} s")
```

`result.p_max` holds the maximum pressure over the last 1000 steps, on the user grid. `result.u_max`
holds the maximum of each particle-velocity component.

## Plotting

```python
import matplotlib.pyplot as plt

plt.imshow(result.p_max.T / 1e3, cmap="viridis", extent=[0, nx * dx * 1e3, ny * dx * 1e3, 0])
plt.colorbar(label="max pressure [kPa]")
plt.xlabel("x [mm]"); plt.ylabel("y [mm]")
plt.show()
```

## The same in 3D

`simulate_3d` takes the same arguments with 3D arrays:

```python
from pstd_elastic import simulate_3d

shape = (96, 96, 128)
bone = np.zeros(shape, bool); bone[:, :, 40:62] = True
medium = Medium(np.where(bone, 2800.0, 1500.0), np.where(bone, 1400.0, 0.0),
                np.where(bone, 1850.0, 1000.0), np.where(bone, 16.0, 0.0022), np.where(bone, 16.0, 0.0))
mask = np.zeros(shape, bool); mask[:, :, 1] = True
plane = np.zeros(shape, bool); plane[:, :, 100] = True

dt = cfl_time_step(medium, 0.3e-3)
nt = 4000
res = simulate_3d(medium, 0.3e-3, dt, nt, StressSource.cw(mask, 1e5, 0.5e6),
                  Sensor(record_start=nt - 600, mask=plane, phasor_frequency=0.5e6, order="C"))
amplitude = np.abs(res.phasor).reshape(96, 96)      # pressure amplitude on the plane
```

## Next steps

- [User guide](user_guide.md): sources, sensors, the absorbing layer and memory.
- [Coming from k-Wave](kwave_migration.md): how k-Wave inputs map onto `pstd-elastic`.
- [Examples](examples.md): complete scripts with figures.
