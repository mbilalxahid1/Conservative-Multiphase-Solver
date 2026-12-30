# Key Results

These results compare the new conservative method with the original FIVER method, a sharp-interface finite volume method. The setup of each case is described in [`Benchmark Cases`](../Benchmark%20Cases).

## 1. Shock-induced bubble collapse (2D)

A shock wave in water collapses an air bubble. Colors show the pressure and the white line is the bubble surface. In each picture, the upper half is computed with the new method and the lower half with the original method.

<img src="bubble_collapse.png" width="850">

Video: [`Media2.mp4`](Media2.mp4)

**Total mass error.** The total mass of water and air should stay constant. The error is divided by the initial mass of the bubble.

<img src="Picture4.png" width="650">

**Total energy error.** The error is divided by the initial energy of the bubble.

<img src="Picture5.png" width="650">

The mass and energy of the bubble are very small compared with those of the surrounding water, so errors far above 1 are possible in these two figures.

## 2. Expanding high-pressure slab (1D)

A thin high-pressure region (material 2) expands in both directions. All quantities are non-dimensional.

**Density at the end of the simulation.** The two methods give nearly the same density profile.

<img src="Picture1.png" width="650">

**Mass error of material 2.** With the original method, the mass of the expanding material is wrong by up to about 16%. With the new method, it is conserved.

<img src="Picture2.png" width="650">

**Total mass error.** The error is divided by the initial mass of material 2.

<img src="Picture3.png" width="650">

## 3. Expansion of a high-pressure region (1D video)

Pressure (Pa) while a high-pressure region expands into its low-pressure surroundings.

Video: [`Media1.mp4`](Media1.mp4)

## Reference

- C. Farhat, J.-F. Gerbeau, and A. Rallu, "FIVER: A finite volume method based on exact two-phase Riemann problems and sparse grids for multi-material flows with large density jumps," *Journal of Computational Physics* 231, 6360-6379 (2012). [doi:10.1016/j.jcp.2012.05.026](https://doi.org/10.1016/j.jcp.2012.05.026)
