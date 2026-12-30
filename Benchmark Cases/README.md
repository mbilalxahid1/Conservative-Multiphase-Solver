# Benchmark Cases

This folder describes the benchmark and test cases of the solver, so that they can be repeated with this code or with any other solver. The case files stay in the `1D Solver` and `2D Solver` folders, because the main scripts read them from there.

All cases use the Noble-Abel stiffened-gas equation of state. Below, `gamma` is the ratio of specific heats and `p_c` is the stiffening pressure.

## Summary

| Case | File | Reference |
|---|---|---|
| 1. Shock-induced bubble collapse (2D) | [`case_2D_ShockBubbleCollapse.py`](../2D%20Solver/case_2D_ShockBubbleCollapse.py) | Maltsev et al. (2024), Sec. 3.5 |
| 2. Pressure-driven bubble expansion (2D) | [`case_2D_ExplosionShyue98.py`](../2D%20Solver/case_2D_ExplosionShyue98.py) | Shyue (1998) |
| 3. Gas-gas shock tube (1D) | [`case_1D_shock_tube.py`](../1D%20Solver/case_1D_shock_tube.py), [`case_1D_shock_tube_2.py`](../1D%20Solver/case_1D_shock_tube_2.py) | Rallu (2009), Fig. 4.12 |
| 4. Gas-liquid shock tube (1D and 2D) | [`case_1D_Rallu_5.py`](../1D%20Solver/case_1D_Rallu_5.py), [`case_2D_Rallu_5.py`](../2D%20Solver/case_2D_Rallu_5.py) | Rallu (2009), Fig. 4.15 |
| 5. Expanding high-pressure slab (1D) | [`case_1D_expanding_slab.py`](../1D%20Solver/case_1D_expanding_slab.py) | Qualitative test |
| 6. Expanding water vapor in liquid water (1D) | [`case_1.py`](../1D%20Solver/case_1.py) | Qualitative test |
| 7. Moving interfaces at constant pressure (2D) | [`case_2D_CircleAdvection.py`](../2D%20Solver/case_2D_CircleAdvection.py), [`case_2D_VolumeCircle.py`](../2D%20Solver/case_2D_VolumeCircle.py), [`case_2D_DiagonalAdvection.py`](../2D%20Solver/case_2D_DiagonalAdvection.py) | Exact solution (translation) |

## 1. Shock-induced bubble collapse (2D)

A Mach 1.72 shock wave in water hits an air bubble and makes it collapse. This case tests mass and energy conservation under strong compression, as in cavitation.

| Region | Density (kg/m³) | Velocity in x (m/s) | Pressure (Pa) | gamma | p_c (Pa) |
|---|---|---|---|---|---|
| Water behind the shock (x < 0.0066 m) | 1323.65 | 681.058 | 1.9 × 10⁹ | 4.4 | 6 × 10⁸ |
| Water ahead of the shock | 1000 | 0 | 10⁵ | 4.4 | 6 × 10⁸ |
| Air bubble | 1 | 0 | 10⁵ | 1.4 | 0 |

- Domain: 0.024 m × 0.024 m, 520 × 520 cells
- Bubble: center (0.012, 0.012) m, radius 0.003 m
- Boundaries: outlet on the left and right, slip wall on the top and bottom
- End time: 6.2 µs

## 2. Pressure-driven bubble expansion (2D)

A high-pressure gas bubble expands in a liquid. All quantities are non-dimensional.

| Region | Density | Velocity | Pressure | gamma | p_c |
|---|---|---|---|---|---|
| Liquid | 0.991 | 0 | 3.059 × 10⁻⁴ | 5.5 | 1.505 |
| Gas bubble | 1.241 | 0 | 2.753 | 1.4 | 0 |

- Domain: 1 × 1, 200 × 200 cells
- Bubble: center (0.5, 0.5), radius 0.2
- Boundaries: far field
- End time: 0.058

## 3. Gas-gas shock tube (1D)

Two gases with different `gamma` are separated at x = 0.5. All quantities are non-dimensional. `case_1D_shock_tube.py` uses constant reconstruction and `case_1D_shock_tube_2.py` uses linear reconstruction, with the interface at x = 0.5001.

| Region | Density | Velocity | Pressure | gamma |
|---|---|---|---|---|
| Left | 1.0 | 0 | 1.0 | 1.4 |
| Right | 0.125 | 0 | 0.1 | 1.2 |

- Domain: 0 to 1, 200 cells
- End time: 0.15

## 4. Gas-liquid shock tube (1D and 2D)

A gas at low pressure is separated from a liquid at very high pressure at x = 0.3 m. The 2D file runs the same problem on 200 × 5 cells, to check the 2D solver.

| Region | Density (kg/m³) | Velocity (m/s) | Pressure (Pa) | gamma | p_c (Pa) |
|---|---|---|---|---|---|
| Gas (left) | 50 | 0 | 10⁵ | 1.4 | 0 |
| Liquid (right) | 1000 | 0 | 10⁹ | 4.4 | 6 × 10⁸ |

- Domain: 0 to 1 m, 200 cells
- End time: 0.20 ms (1D), 0.24 ms (2D)

## 5. Expanding high-pressure slab (1D)

A thin high-pressure region expands in both directions, so two interfaces move at the same time. All quantities are non-dimensional.

| Region | Density | Velocity | Pressure | gamma |
|---|---|---|---|---|
| Surroundings | 1.0 | 0 | 1.0 | 1.4 |
| Slab (0.48 < x < 0.52) | 5.0 | 0 | 10.0 | 1.4 |

- Domain: 0 to 1, 200 cells
- End time: 0.1

## 6. Expanding water vapor in liquid water (1D)

Water vapor at 100 MPa expands in liquid water at 0.1 MPa. Phase transition is not active in this case.

- Domain: −20 mm to 20 mm, 1000 cells
- Vapor region: −0.5 mm < x < 1.5 mm
- Liquid water: gamma = 2.057, p_c = 1.066 × 10⁹ Pa
- Water vapor: gamma = 1.327, p_c = 0
- End time: 5 µs

## 7. Moving interfaces at constant pressure (2D)

A region of a second material moves with the surrounding flow. Pressure and velocity are the same everywhere, so the exact solution is a simple translation. This isolates the errors of the interface motion.

| File | Shape | Velocity (x, y) | Pressure | Cells | End time |
|---|---|---|---|---|---|
| `case_2D_CircleAdvection.py` | Circle, radius 0.15 | (20, 15) | 10⁵ | 24 × 24 | 1.0 × 10⁻³ |
| `case_2D_VolumeCircle.py` | Circle, radius 0.15 | (0.1, 0.05) | 1.0 | 32 × 32 | 0.02 |
| `case_2D_DiagonalAdvection.py` | Square, side 0.25 | (40, 30) | 10⁵ | 20 × 20 | 1.5 × 10⁻³ |

The density is 1.0 in the surroundings and 2.0 inside the moving region.

## References

- A. Rallu, *A Multiphase Fluid-Structure Computational Framework for Underwater Implosion Problems*, Ph.D. thesis, Stanford University (2009).
- K.-M. Shyue, "An efficient shock-capturing algorithm for compressible multicomponent problems," *Journal of Computational Physics* 142, 208–242 (1998). [doi:10.1006/jcph.1998.5930](https://doi.org/10.1006/jcph.1998.5930)
- V. Maltsev, M. Skote, and P. Tsoutsanis, "High-order hybrid DG-FV framework for compressible multi-fluid problems on unstructured meshes," *Journal of Computational Physics* 502, 112819 (2024). [doi:10.1016/j.jcp.2024.112819](https://doi.org/10.1016/j.jcp.2024.112819)
