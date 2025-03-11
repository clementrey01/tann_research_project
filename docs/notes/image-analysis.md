# Image analysis

The focus here is on two things :
- [ ] Using AI to calculate the microstructure based on statistical descriptors set by user ;
- [ ] Using autoencoders to calculate the microstructure with its own set of descriptors.

This file is linked to the [Numerical Simulations file](numerical_simulations.md). Here it assumes that numerical simulations can be processed.
 
There are several keypoints which have to be addressed :

- How to extract meaningful data from a real, uncropped, pixelated, noisy image ;
- Which statistical descriptors to use ? 
  - Namely anisotropic, heterogeneous descriptors ?
- Which methods to use to generate the said microstructure ? GRF + Topo, GAN, autre ?
- Finally, how to implement AI in it ?
  - Do we use AI with the uncleaned image ? 
  - Do we use AI to determine descriptors ?
  - Do we directly use AI to reconstruct the microstructure and let it be a "black box" ?

This is based on  [@eisenhardtSurrogateMaterialMicrostructure]  with other references, namely  [@torquatoRandomHeterogeneousMaterials2002b]. 

## Bibliography

- Overview : 14, 15, 16
- Packing-based : 17
- GRF : 14, 18
- energy minimization : 19, 20, 5
- packing + GRF : 21, 22
- Deep Learning : 23, 24
- Efficient global optimization : 25
- Surrogate microstructure : 21, 26
- Details of GRF generation : 33, 26, 24
- Range of descriptors : 16, 14, 35, 36
- two point correlation : 14
- linear path : 14, 37
- algorithms : 38
- solidity : 35
- implementation of algorithm using EGO : 39    

## Extract meaningful data from real-world

To be continued


## Use of statistical descriptors

### Global descriptors

Descriptors which are averaged on the entire sample. For inhomogeneous samples they must become local descriptors (global on a RVE)

- Correlation functions :
  - n-point correlation function S<sub>n</sub> : Work great for ergotic materials, but computationally expensive for inhomogeneous materials [@torquatoRandomHeterogeneousMaterials2002b, 283]. S<sub>1</sub> is the density function, S<sub>2</sub> gives information on the connectivity, spatial distribution and spatial correlation (periodicity) of inclusions, etc. 
- Lineal path function : give information on how connected a phase is, on how big one pore is. Can be extended to anisotropic media, however computationally expensive. **Doesn't exist in three dimensions** (at least according to [@torquatoRandomHeterogeneousMaterials2002b]) + doesn't give information on the shape of the pore (how tortuous is it)
- Surface correlation function : Helps understand the distribution of surfaces, can be used in 2-phase systems. Problem : mathematically complex and very sensitive to imaging
- **The package porespy or scikit-learn to visualize and analyse images with pores, like with statistical correlation**

### Local descriptors

Descriptors which capture local information

- Pore area : Useful to determine the area, easy to calculate
- Size : in [@torquatoRandomHeterogeneousMaterials2002b]  it is only distance-dependent, hence for spherical inclusions. If orientation dependent it becomes similar to the lineal path function
- Ellipticity : 
- Solidity

## Methods to generate microstructure

- Packing-based ([@chakrabortyPhasefieldApproachModel2016]), use log-normal size distribution to generate circular inclusions
- Optimisation-based : Minimize an objective function. Most accurate, but **extremely computationally expensive** (see [@jiaoModelingHeterogeneousMaterials2008] and more recent papers about hierarchical and anisotropic media)
	- Phase-recovery : faster, but still high cost. Need to see more
- Stochastic function approximation : Learning the microstructure. Do not work with 2-point statistics ? according to [@robertsonEfficientGenerationAnisotropic2022] but much faster than optimization
	- **Need to investigate** GANs, etc etc. Learns the transformation between a random white noise image and the microstructure image. **If I understand well**, white noise => statistically independent. learns to generate a microstructure with appropriate stats. Different white noise => different generated microstructure but same stats. Seems to work amazingly for statistically close structures, **but not if different microstructure**. disturbing GAN hyperparameters could make it work ? [@robertsonEfficientGenerationAnisotropic2022] 
	- Parametrized random field : assumes specific structure of stochastic fn ? **Do not require training data** [@robertsonEfficientGenerationAnisotropic2022], and GRF are entirely defined by parameter functions (mean and covariance). But due to challenges of acceptable autocovariance fns, only radially isotropic functions ? (**no good**) aparently [@gaoUltraefficientReconstruction3D2021] managed **anisotropic** parametrization, need to investigate. **[@robertsonEfficientGenerationAnisotropic2022]** defines anisotropic covariance function, BUT of **homogeneous** (statistically periodic) random structures. Choice of covariance and mean ==> Choice of interface properties. **Need to find inhomogeous formulations in literature**
	- 

