# Conservative-Multiphase-Solver

A finite-volume solver in Python for compressible multiphase flows, focusing on cavitation and bubble dynamics. It tracks moving interfaces on a fixed mesh and uses a conservative Riemann-based formulation to improve mass and energy conservation in 1D and 2D simulations.

**Author:** Muhammad Bilal, Ph.D. candidate, Department of Aerospace and Ocean Engineering, Virginia Tech

## Why conservation matters

When a bubble grows or collapses, its wall moves across the cells of the mesh. In many sharp-interface methods, the cells on the two sides of the wall exchange unequal amounts of mass, momentum, and energy, and these errors build up over time. This repository provides methods that correct these errors, and benchmark cases to test them.

## Key results

**Shock-induced bubble collapse.** A shock wave in water collapses an air bubble. Colors show the pressure and the white line is the bubble surface. In each picture, the upper half is computed with the new conservative method and the lower half with the original FIVER method. [Watch the video](Key%20Results/Media2.mp4)

<img src="Key%20Results/bubble_collapse.png" width="850">

**Conservation of mass and energy in the same case.** With the original method, the error in the mass of the bubble averages about 80% after the collapse (left). With the new method, it stays close to zero. The total energy of water and air (right) should stay constant; it drifts away with the original method and stays close to its initial value with the new method. The energy error is divided by the initial energy of the bubble, which is very small compared with that of the surrounding water, so values far above 1 are possible.

<img src="Key%20Results/bubble_mass_error.png" width="420"> <img src="Key%20Results/Picture5.png" width="420">

More figures and videos are in [`Key Results`](Key%20Results).

## Repository contents

| Folder | Contents |
|---|---|
| [`1D Solver`](1D%20Solver) | 1D solver: main script `run_case_spyder.py`, solver modules in `models`, and case files |
| [`2D Solver`](2D%20Solver) | 2D solver: main script `run_case_2d.py`, solver modules in `models`, case files, and verification scripts |
| [`Benchmark Cases`](Benchmark%20Cases) | Setup, initial conditions, and references of all benchmark and test cases |
| [`Key Results`](Key%20Results) | Result figures and videos |

## Methods

When the interface crosses a cell, the state of that cell must be updated for its new material. The method is selected with `phase_change` in the case file:

| Option | Available in | Description |
|---|---|---|
| `Extrapolation` | 1D, 2D | Standard update from neighboring cells of the same material |
| `Conservation` | 1D | Records the flux mismatch at the interface and uses it to correct the crossed cell |
| `Relaxation` | 1D | Applies the recorded correction over several time steps |
| `Volume` | 1D, 2D | Tracks the conserved quantities of both materials inside the cells cut by the interface |

The solver also uses a level-set description of the interface, two-material Riemann problems at the interface, the Noble-Abel stiffened-gas equation of state, and second-order Runge-Kutta time integration.

## How to run

Requirements: Python 3 with NumPy, Numba, and Matplotlib.

```bash
pip install numpy numba matplotlib
```

**1D.** Choose the case in the line `from case_1D_expanding_slab import get_config` of `run_case_spyder.py`, then run:

```bash
cd "1D Solver"
python run_case_spyder.py
```

**2D test case** (moving circular interface, 32 x 32 cells):

```bash
cd "2D Solver"
python run_volume_2d.py
```

**2D shock-induced bubble collapse** (520 x 520 cells, a long run intended for a multi-core machine):

```bash
cd "2D Solver"
python run_case_2d.py
```

The results are written to the folder named in each case file and can be opened in ParaView.

## Planned releases

- Full set of benchmark and validation cases, with the journal article in preparation
- Phase-transition model for cavitation
- Reduced-order and machine-learning models trained on these simulations

## Related work

- M. Bilal, X. Zhao, P. Zhong, and K. Wang, "Enforcing Conservation in Sharp-Interface Finite Volume Methods for Multiphase Flows," 79th Annual Meeting of the APS Division of Fluid Dynamics, 2026. [Abstract](https://dfd-meeting.aps.org/dfd/2026/events/M44/1)
- M. Bilal and A. Renganathan, "Convolutional regularized least squares framework for reduced-order modeling of transonic flows," *Physics of Fluids* 38, 036107 (2026). [Article](https://doi.org/10.1063/5.0314054), [code](https://github.com/csdlpsu/crls)

## License

GNU Affero General Public License v3.0. See [`LICENSE`](LICENSE).
