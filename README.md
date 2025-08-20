# TANN Research Project

## Overview

This research project aims at using AI to accelerate surrogate microstructure generation from statistical parameters or images on the one hand, and to accelerate mechanical simulation of random structures. Furthermore, it also aims at creating the inverse model, which aims at determining the microstructure given the wanted mechanical behaviour.  
This project relies heavily on the [Thermodynamics-based Artificial Neural Networks](https://github.com/filippo-masi/TANN-multiscale) of Filippo Masi and Ioannis Stefanou.

So far, this project is able to :


  - [ ] Reconstruct a surrogate structure from parameters
    - [ ] A 2D structure with circular porosities
    - [ ] A 3D structure with spherical porosities


## Useful Files 

The useful files for the internship report are located in the following directoriies :
- **src/microstructure_generator** : Contains the codes to generate the surrogate microstructure from parameters, and an extensive README file.
- **src/models/convex_NNs.ipynb** : Jupyter notebook containing all the codes to train the convex neural networks.
- **src/Synchrotron** : Contains the codes to analyze the synchrotron data, some synchrotron images, and a README file.

## Setup Instructions

This project relies on :
- **Python 3.13** for the language
- **Anaconda** for managing the environment and the utilities. The file to install all utilities is *environment.yml*. Namely, it relies on **Pytorch**.
