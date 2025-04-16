
# Questions to answer

- [ ] List of all possible AI models, their advantages and limits

Questions to ask per model : 
- [ ] How to reduce the number of weights, and make the model interpretable ?
- [ ] How to make the model consistent with physics ? 
- [ ] How to make the model generalizable and extrapolate it ?

Additional questions :
- [ ] How to define the loss function and its minimizer ? Negative log-likelihood, KL divergence etc
- [ ] How to define proper regularization techniques ? lasso, ridge, PINN ?
- [ ] How to initialize the models ?
- [ ] How to determine the performance of models ? Shannon information etc
- [ ] How to perform disentanglement ?
- [ ] How to do transfer learning ? What databases to use ?
- [ ] How to extend the number of experiments ?


ANNs, CNNs, PINNs, TANNs, DDCM, GNNs, RNNs, LSTMs, HiDeNN, GCNNs, RCNNs


# PINN

**Based on the lecture of Filippo Masi, needs articles**
Encode physical laws whose evolution can be described by PDEs.
- **The PDE is part of the loss function**
	- Two elements of the loss function :
	- **Supervised** loss related to the data measurements (boundary conditions)
	- **Unsupervised** loss related to the residual of the PDE (calculated via **autograd**)

#### Advantages

- **Physically interpretable !!** without the need of a physically interpretable network
- Promotes the respect of a predefined PDE
- (A priori) only targets loss function ==> Freedom to choose a model (?)
- Can recover physical laws by learning the PDE model parameters

#### Drawbacks

- Need to know the equation - not easy for complex materials, path dependency, multiscale (?)
- PDE only defined in the loss function ==> No guarantee

#### Precautions

- Accounting for physical biases (?)
- Employing a sufficiently expressive NN architecture
- An adequate number of time (collocation) points (ie points where to measure PDE loss)


# TANN

**Based on the lectures of Filippo Masi, needs articles**
Learns free energy and other potential energies through the framework of thermodynamical inequalities

#### Process

Three models :
1. Free energy density : one hidden layer with GELU. Uses l1 norm penalty on the weights of the input layer  to identify the useful internal variables
2. Evolution equation network (relates internal variables with P, T etc) : three hidden layers with GELU
3. Internal variables network (from internal coordinates to internal variables) : encoder-decoder, two hidden layers with RELU, initialized with many output values and uses l1 norm penalty to reduce the number of outputs (see GBB11 from Gatti course about RELU)

#### Advantages

- Can model a wide range of physical phenomena (plasticity, etc) without the need of an explicit PDE
- Can find the evolution equations of internal variables without the need of stating them via Onsagerian equations (for example) ==> General
- Can reconstruct strain fields (internal coordinates) from the few internal variables with the decoder, including localized ones

#### Drawbacks

- Number of parameters ? Especially if no disentanglement assumed 
- Need for strain field (see Masi article). likely not applicable in our case

#### Precautions

- Identifies the internal variables (dissipation) from the internal degrees of freedom ==> Care to define them
- Carefully define the thermodynamical framework : which thermodynamic potential, which hypotheses on tensors etc


# Autoencoder

# Variational Autoencoder

# CLIP model

# GAN

# CNN

# RNN

# LSTM

# GNN

# KAN

# TKAN

# HIDENN

# UNETS

# (EFENN / FENNI)



