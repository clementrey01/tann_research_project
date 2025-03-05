# TANN Research Project

## Overview

This research project aims at using AI to accelerate surrogate microstructure generation from statistical parameters or images on the one hand, and to accelerate mechanical simulation of random structures. Furthermore, it also aims at creating the inverse model, which aims at determining the microstructure given the wanted mechanical behaviour.  
This project relies heavily on the [Thermodynamics-based Artificial Neural Networks](https://github.com/filippo-masi/TANN-multiscale) of Filippo Masi and Ioannis Stefanou.

So far, this project is able to :

- [ ] Recontruct a surrogate structure from an image

  - [ ] Determine the key parameters of an image

  - [ ] Reconstruct a surrogate structure from parameters
    - [ ] A 2D structure with circular porosities
    - [ ] A periodic 2D structure
    - [ ] A random 2D structure
    - [ ] A 3D structure with spherical porosities
    - [ ] A periodic 3D structure
    - [ ] A random 3D structure

- [ ] Simulate the mechanical behaviour of a numerical structure

  - [ ] Extract the main components of the strain field of a structure
    - [ ] A 2D structure with circular porosities
    - [ ] A periodic 2D structure
    - [ ] A random 2D structure
    - [ ] A 3D structure with spherical porosities
    - [ ] A periodic 3D structure
    - [ ] A random 3D structure
  
  - [ ] Determine the mechanical properties from the strain field
    - [ ] A 2D structure with circular porosities
    - [ ] A periodic 2D structure
    - [ ] A random 2D structure
    - [ ] A 3D structure with spherical porosities
    - [ ] A periodic 3D structure
    - [ ] A random 3D structure



## Setup Instructions

This project relies on :
- **Python 3.12** for the language
- **Anaconda** for managing the environment and the utilities. The file to install all utilities is *environment.yml*. Namely, it relies on **Pytorch**.
