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

This is based on @eisenhardtSurrogateMaterialMicrostructure with other references.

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

Descriptors which are averaged on the entire sample.

- Correlation functions :
  - Two-point correlation function S<sub>2</sub> : 
- Lineal path functions:

### Local descriptors

Descriptors which capture local information

- Pore area
- Size
- Ellipticity
- Solidity

## Methods to generate microstructure

