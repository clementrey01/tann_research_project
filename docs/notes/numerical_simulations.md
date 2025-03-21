# Numerical simulations

Starting point : article [@khristenkoStatisticalFrameworkGenerating2020] , 

- [x] Install Amitex FFT and see how it works
- [ ] Talk with Alexandre about PGD, application to porous materials.

## Questions 

###### To Thomas / Andrei / Manas
- [ ] What is the limit of material behaviour (elastic, visco etc) ?
- [ ] What is its limit about complex loading ? large deformations / rotations

###### To Alexandre / Ioannis / Andrei
- [ ] Is it better to perform dimension reduction on finite results or on the base structure ?
- [ ] For POD, on what is SVD performed ? The mesh or the strain field ?
- [ ] Do we perform it on FEM or FFT ?
- [ ] How to parametrize a mesh so that it can depend solely on parameters ? How to find them ?


on veut sigma / epsilon ou moy(sigma) moy(epsilon) ? comment avoir max(sigma) max(epsilon) ?
se renseigner sur algo convergence


## PGD, FFT, FEM, POD, what to choose ? 

- FEM : generally the best, but very very computer expensive
	- + if complicated microstructure ==> FE², other FE ==> EXTREMELY computer expensive
	- Curse of dimensionality with fine mesh, redo the full calculations all the time
- FFT : Fast, reliable, not limited to simpler structures
	- Periodic boundary conditions => Homogeneous
	- Does not seem limited about constitutive laws ?
	- Seems limited to large deformations / rotations
- POD : (Need to understand more about it) Mesh the structure, then
	- Extract the main components of the mesh (SVD to mode m), create compressed mesh, and perform FEM on it ?
	- Or : Compute the strain field, SVD to mode m, and find stress field based on compressed strain field ?
	- Problem : Necessity to do FEM everytime, even on similar structures (same as FFT or FEM then)
- PGD : Put the parameters inside the potential energy formulation ==> the analytical solution depends on the parameters ==> to find the solution with different value of parameters, just change the value of them and tadaa solution (very fast)
	- Problem : Analytical solution is parameter-dependent ==> Hassle
	- ==> Alexandre developed NN-PGD : analytical solution approximated by NN, just need to change def of parameters in Potential energy formulation
	- Problem 2 : Not robust to change of topology (holes), not robust so far to areas with too different mechanical behaviour (almost void/material typically)
	- BUT Possibility : 
		- Have n meshes E_i (each different structure) whose structure depends on parameters l, so that E(x, l) = sum (E_i (x) l_i)). Then SVD on that (sum till mode m) then PGD on the parametrized compressed mesh => to find next stress field just change value.
