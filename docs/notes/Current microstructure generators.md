
## To use

**Tesselations :** Neper or Mérope
**Sphere packings :** Mérope
**Random fields :** Mérope or code of Philip



## [Mérope](https://github.com/MarcJos/Merope/)

Generate **periodic random microstructures** (but sphere packing), with included FFT / FEM simulations, for RVEs

Namely : (multi-layer) sphere-packings, (sphero-)polyhedral inclusions, Gaussian random fields, polycrystals + boolean combination of them

Read their study about voxel optimization it's interesting

- Can generate **sphere packings** very efficiently
	- up to thousands of spheres easily (tops at 200k)
	- Generate monodisperse or polydisperse packings
	- Generate multilayer packings
	- Distribution set by user. I guess I should make a script to generate lognormal for example, not a big deal
- **Polycrystals** : fast (thanks to Voro++ Laguerre and Voronoi implementation)
	- Can impose **anisotropy and volume** of crystals
- Random fields:
	- **Stationary Gaussian random fields of zero mean**
	- Both the **covariance function and the nonlinear transform** can be optimized to mimic properties measured on experimental samples
- Complex structures
	- **Boolean combination and masks** of the simple structures
- **Meshing only for simple structures**
	- Periodic mesh is adapted to microstructure to avoid artifacts


## [MicroStructPy](https://docs.microstructpy.org/en/latest/)

Generates **non-periodic RVEs** of **tesselated geometries** (polycrystals, amorphous, voids) and visualizes them

- Generated from seeds to create tesselations and meshes from these tesselations
	- Can choose fine (preserves the shape) or not (creates a ~ Voronoi)
	- Can create voids
- Seeds :
	- Spheres, ellipses
	- control of the distribution of volume fraction, aspect ratio, orientation
- Beautiful visualization


## [Microgen](https://github.com/3MAH/microgen)

**Generates RVEs Only for meshing**. Generates : Lattice structures, TPMS, Voronoi tesselations, simple inclusions, and boolean combination of them. Exports them to GMSH
- Uses NEPER for Voronoi tesselations
- Lattices : honeycomb, octet truss, others ?
- Spheres, polyhedra, ellipses, etc
- Fibers
- Boolean operations on all structures

## [Neper](https://neper.info/)

- Generate polycrystalline materials. Very complete for tesselations and high performance computing. Can generate them from statistical descriptors or EBSD


## [Porespy](https://porespy.org/)

Calculate image statistics and generate artificial images from it, namely spheres, cylinders and GRF
Targeted for porous media


## [Pymicro](https://pymicro.readthedocs.io/en/latest/)

Automatically load, analyse, visualize etc datasets for in-situ data analysis of 3D samples via synchrotron measurements or other measurements. Targeted for polycrystalline materials.


## [OOF](https://www.ctcms.nist.gov/oof/)

**Generate microstructure from an image**
need to investigate more


## [Porous Microstructure Generator](https://danielniblett.com/porous-microstructure-generator/)

**GUI, only Windows/MAC** . though looks very nice, can generate foam, waved patterns, spheres etc


## [Kanapy](https://github.com/AHartmaier/Kanapy)

**Generate polycrystalline structures based on statistical descriptors**

- Targeted for EBSD, so polycrystalline materials
- Can handle periodicity


## [GRFsaw](https://github.com/larsblatny/GRFsaw)

**Only GRF generation**, reconstructed from statistical description (can get inspiration for multiprocessing)
