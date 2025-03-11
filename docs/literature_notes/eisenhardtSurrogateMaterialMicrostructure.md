---
Title: "Surrogate Material Microstructure Generator of the Buffer Layer for TRISO Nuclear Fuel Particles"
Year: 'Error: `format` can only be applied to dates. Tried for format object'
Journal: ""
Authors: " Eisenhardt Philipp , Khristenko Ustim , Wohlmuth Barbara , Constan Andrei ,"
---
> [!Cite]
> 1. Eisenhardt, P., Khristenko, U., Wohlmuth, B. & Constan, A. Surrogate Material Microstructure Generator of the Buffer Layer for TRISO Nuclear Fuel Particles.

>[!Synth]
>**Contribution**:: Extended the combination GRF + topological support by implementing ellipsoidal porosities in topology + Efficient global optimization
>
>**Related**::  [[@khristenkoStatisticalFrameworkGenerating2020]] 
>

>[!md]
> **FirstAuthor**:: Eisenhardt, Philipp  
> **Author**:: Khristenko, Ustim  
> **Author**:: Wohlmuth, Barbara  
> **Author**:: Constan, Andrei  
~    
> **Title**:: Surrogate Material Microstructure Generator of the Buffer Layer for TRISO Nuclear Fuel Particles  
> **Year**:: Error: `format` can only be applied to dates. Tried for format object   
> **Citekey**:: eisenhardtSurrogateMaterialMicrostructure  
> **itemType**:: journalArticle  
> **Journal**:: **    

### Tags

#amitex 
#brittle_fracture 
#efficient_global_optimization 
#elastic 
#ellipsoidal_inclusions 
#fast_fourier_transform 
#fib-sem 
#gaussian_random_field 
#heterogeneous 
#homogenization 
#image_analysis 
#isotropic 
#matern_kernel 
#numerical_simulations 
#random 
#random_walk 
#statistical_descriptors 
#surrogate_modeling 
#tomography 
#topological_support
> [!LINK] 
>
>  [PDF](file:///home/clement/snap/zotero-snap/common/Zotero/storage/2ZVURICS/Eisenhardt%20et%20al.%20-%20Surrogate%20Material%20Microstructure%20Generator%20of%20the%20Buffer%20Layer%20for%20TRISO%20Nuclear%20Fuel%20Particles.pdf).

> [!Abstract]
>
> The buffer layer of Tristructural Isotropic Nuclear Fuel (TRISO) particles has been shown to be failure sensitive part of TRISO nuclear fuel. We present a surrogate material model for generating microstructure samples reproducing the morphology of the real material. The generator is based on Gaussian random fields, with a Mate´rn kernel and a topological support field defined through ellipsoidal inclusions clustered by a random walk algorithm. We identify the surrogate model parameters by minimizing misfits in a list of statistical and geometrical descriptors of the material microstructure. The misfit is minimized with respect to a dataset of FIB-SEM tomography across the buffer layer thickness. We evaluate the performance by applying mechanical modeling with problems of linear elastic homogenization and linear elastic brittle fracture material properties and comparing the behaviour of the dataset microstructure and the surrogate microstructure. This shows good agreement between the dataset microstructure and the generated microstructures over a large range of porosities.
>.
> 
# Notes

- Novel generator of surrogate andom structures
	- **2D slices reconstruction**
	- Uses topological support with **ellipsoidal inclusions**
	- With GRF generated with **Matern kernel**
	- Minimization of surrogate wrt statistical/geometrical parameters with **efficient global optimization**
	- Uses **inhomogeneous** and **isotropic** parameters

- Dataset from **FIB-SEM experiments**

- Numerical simulations involving **FFT** (Amitex)
	- **2D simulations**
	- Linear elastic homogenization
	- Elastic brittle fracture
	
- **Overall good agreement** with dataset experiments
	- **Too many pore clustering** (too dense when many pores, not dense enough when not many pores)
	- **Pores too round** due to the generation methods
	- Porosity increase==> Less agreement (more anisotropic and complex)


# Annotations


<mark style="background-color: #ffd400">Quote</mark>
> This work builds onto the hybrid approach with Gaussian Random Field and underlying topological support

<mark style="background-color: #ffd400">Quote</mark>
> Additionally, the identification method has been extended using the method of efficient global optimization (EGO) to identify the parameters

<mark style="background-color: #ffd400">Quote</mark>
> the size of the inclusions (black) is well represented. However, the surrogate slices show regions with very low porosities that are less present in the dataset slices.

<mark style="background-color: #ffd400">Quote</mark>
> can be explained by the topological support and the clustering, where the clustering leads to an accumulation of pores in a region and a lack of pores in another region

<mark style="background-color: #ffd400">Quote</mark>
> pores from the dataset microstructure frequently show sharp edges that are not observed in the surrogate microstructure.

<mark style="background-color: #ffd400">Quote</mark>
> The S2 correlation function and lineal path function (see 8a) get matched very well at low separations. At higher distances (greater 200 nm), the S2 correlation function of the surrogate microstructure includes an overestimation the correlation between points

<mark style="background-color: #ffd400">Quote</mark>
> can be attributed to the clustering of pores in regions leading to an overestimation of the correlation function in these regions.

<mark style="background-color: #ffd400">Quote</mark>
> The pore size distributions show a good representation of the dataset pore sizes in the surrogate microstructure pore sizes

<mark style="background-color: #ffd400">Quote</mark>
> he dataset mi20 crostructure has fewer very small pores but slightly more very large pores (see the cutout of the tail of the distribution).

<mark style="background-color: #ffd400">Quote</mark>
> solidities in a range between 0.7 to 0.98 get approximated well.

<mark style="background-color: #ffd400">Quote</mark>
> the surrogate microstructure slices have very few pores with a solidity below 0.7 and a density that is too high for perfectly convex pores (solidity of 1).

<mark style="background-color: #ffd400">Quote</mark>
> At low porosities, the difference between the surrogate elastic moduli and dataset elastic moduli is low, particularly in ey.

<mark style="background-color: #ffd400">Quote</mark>
> higher porosities, the deviation increases, particularly in ex.

<mark style="background-color: #ffd400">Quote</mark>
> artially be attributed to the few dataset slices at higher porosities.

<mark style="background-color: #ffd400">Quote</mark>
> the morphology of slices with very high porosity is more complex,

<mark style="background-color: #ffd400">Quote</mark>
> the error between the surrogate and dataset stiffness remains is lower at lower stiffnesses

<mark style="background-color: #ffd400">Quote</mark>
> At low porosities, the directional elastic moduli get approximated well. However, the overestimation of the stiffnesses increases with increase in volume fraction,

<mark style="background-color: #ffd400">Quote</mark>
> the anisotropy of elastic moduli for porosities over around 10 % . This anisotropy and stronger direction ey does not get captured in the surrogate model as all the parameters of the generator are assumed to be isotropic.

<mark style="background-color: #ffd400">Quote</mark>
> three dimensional simulations should be conducted including thermomechanical coupling, which can include more complex boundary conditions.

<mark style="background-color: #ffd400">Quote</mark>
> anisotropic effects should be accounted for in future versions of the topological support.
