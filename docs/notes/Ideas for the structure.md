
# Data preparation

##### Dilemma :
1. **Idea 1** : compute the relevant properties : cell size, number of cells, wall thickness, void ratio,... [@masiNeuralIntegrationConstitutive2024]
2. **Idea 2** : let the POD/AE provide us with the appropriate internal variables [@piunnoPODTANNApproachMultiscale2025] [@masiEvolutionTANNIdentification2023]
3. **Idea 3** : do a mix of both

The idea of using POD developed in [@piunnoPODTANNApproachMultiscale2025] seems better than using an AE like in [@masiEvolutionTANNIdentification2023]. However, using predefined internal state variables like in [@masiNeuralIntegrationConstitutive2024] seems also promising, especially to understand the relationship between these properties and the stress-strain relationship. Like Idea 3 details it, a mix of both could be implemented

Then : based on these properties, find the **Statistically Representative Volume Element** (minimal voxel size where the statistical properties converge).

#### Adding noise

$X \sim \overline{X} \mathcal{N}(0, \sigma) , \sigma = \% \frac{\sum |u_{obs}|}{\text{nb of observed degrees of freedom}}$ with % the percentage of noise [@benadyPhysicsaugmentedNeuralNetworks] 

#### Sampling points

Read about sampling techniques :
- LATIN sampling
- Sobol sequences


# Boundary Value Problem

## FFT-based BVP

### Idea

Perform FFT directly on the SRVE. (Part of ) the internal variables would encode the microscopic strain field obtained with DVC / DIC / refined simulation. 
Then, via (supervized) minimization of the strain field error per data point $||\Pi \varepsilon_{sim} - \varepsilon_{obj}||^{\text{data points}}$ , with $\Pi$ a projector, + (unsupervized) global stress equilibrium at the SRVE, $||div(\sigma_{sim}) - f||^{SRVE}$ , the CL is optimized.
#### Advantages
- Fast
- Not heavy on the RAM (with appropriate FFT)

#### Drawbacks
- Check behaviour with high strains (literature exists, but is it good ?)
- How to deal with high contrast of material properties ?


## FEM-based BVP

**Particularly if using DIC**, build a mesh whose nodes are the tracked data points and perform the simulation, minimizing the loss. 
Other idea : Homogeneize the microscale with POD, similar to FFT-based BVP, and do everything else similarly but with FEM.

#### Advantages
- Works with pretty much every behaviour

#### Drawbacks
- Slower than my grandma (especially if coupled with microscale like FE²). Can be relatively fast with FEMxFFT framework ?

# Constitutive laws Model

## Additive EUCLID - NN model
1. Use EUCLID (or another deterministic CL solver) to find a potentially suitable deterministic constitutive law
2. If not converging to an acceptable answer, use NNs to make the deterministic found CL fit better the data. If the answer is very far away, directly use the NNs.
3. Account for noise and uncertainties to avoid overfitting the data

#### Advantages

- Avoid learning simple cases with neural networks, no need to reinvent the wheel
- "Transfer learning" : pre-fit a good enough model and finish the work with the NN, better for convergence ? Yes according to benady

## Use input-convex neural network

If using dissipation pseudo-potential $\phi(\dot{\alpha})$, it being strictly convex automatically enforces the dissipation inequality.
If using the evolution equation of the ISVs instead, then the dissipation inequality has to be enforced by $\partial_{\dot{\alpha}} \phi : \dot{\alpha} \geq 0$ 
The Helmholz free energy is not necessarily convex, but generally is unless instabilities like phase transition.
See discussion in [[#Pseudo-potential]]

[@benadyPhysicsaugmentedNeuralNetworks] suggest only one layer, and no passthrough layer, see thesis for implementation. Weights should be uniformly distributed and **fixed** in the validity domain range ==> prevents "drift" collapsing the input space, enforces expressivity, reduces complexity (divergence), etc. ? 

See  [[#Why not tensor-basis neural networks ?]] for a discussion about tensor invariants and polyconvexity, especially about **how to define the strain inputs**.

Use Softplus function (detailed in [@benadyPhysicsaugmentedNeuralNetworks]), tune the $\beta$ hyperparam with the supervised initialisation (see more in [[#Guidelines]]).

Advantages of the implementation of Benady : for extrapolation, weights far from the database are never updated ==> predict the initialized supervised model (assuming initialized in a sufficiently large interval)

## Maybe use neural integration instead of incremental formulation ?

See [@masiNeuralIntegrationConstitutive2024] for the idea. [@benadyPhysicsaugmentedNeuralNetworks] also uses this technique ? for the history-dependent computation.

## Why not tensor-basis neural networks ?

Use tensor invariants instead as inputs. 
Papers [@linkaNewFamilyConstitutive2023],  [@fuhgLearningHyperelasticAnisotropy2022] and [@lindenNeuralNetworksMeet2023] define the invariants as the symmetries of the material.
Paper [@loiseauFormulationAnisotropicDamage2023] defines the polar decomposition of a generic symmetric 2x2 tensor (can be extended to non-symmetric. 

###### Symmetry-based invariants
[@fuhgLearningHyperelasticAnisotropy2022] uses a regular (polyconvex) NN, invariants allows independence from frame and a simpler representation ? [@linkaNewFamilyConstitutive2023] also use a special set of convex activation functions. [@lindenNeuralNetworksMeet2023] rigorously uses polyconvex settings. Maybe it's not suited for complex non-linearity like history dependence, seems limited to hyperelasticity ?

###### Decomposition-based invariants
This seems the most promising decomposition, see [@loiseauFormulationAnisotropicDamage2023]. For any symmetric tensor $\mathbf{t_s}$, you have : 
$$
\mathbf{t} = \frac{||\mathbf{t}||}{\sqrt{2}} \left ( D_m \mathbf{1} + \sqrt{1 - D_m^2} \ \mathbf{R}(2\theta)\right ) \; , \;
D_m = \frac{tr(\mathbf{t})}{\sqrt{2} ||\mathbf{t}||} \in [-1,1] \; , \;
\mathbf{R}(2\theta) = 
\begin{bmatrix}
cos(2\theta) & sin(2\theta)\\
sin(2\theta) & -cos(2\theta)
\end{bmatrix}
$$
It can easily be extended to general tensors, see the literature note. For 3x3 tensors, it seems more complicated, see harmonic tensors. Should talk again with Flavien in that case.

According to Habibou, invariants can be suited to describe also history-dependent behaviours, since they impose no conditions on the ISVs.

## Use transfer learning

Make a big model able to predict plenty of stuff, then specialize it on the limited data you have
- Pretrained weights ==> Should converge faster

Use the idea developed in [[#Additive EUCLID - NN model]] : have a database of known behaviours, fit it first, then train the NN on it as weight initialization. maybe add some gaussian / uniform noise on them to prevent joint training of the weights ?
## Loss function

Defined in the boundary value problem. Using Newton algorithm (or BFGS/LBFGS) wasn't convincing in [@benadyPhysicsaugmentedNeuralNetworks] even for shallow networks because of the fact a loss function is never strictly convex everywhere.

## Sequential data assimilation

Data is collected at successive time points. Sda could provide a systematic way to propagate uncertainties and to continuously change the behaviour ? Read about the recent S3F technique (again [@benadyPhysicsaugmentedNeuralNetworks]). Could also maybe allow to target new experiments where they are needed (so similar to DDCM ?) For example using UQ for the evolution law, to update the internal variables etc
**Problem** : not robust to high measurement noise ==> Must be teamed with a method robust to noise. I think : maybe use the metric $||div(\sigma) - f||$ , 0 for an admissible solution and not 0 for the simulated one, as the method robust to noise ?
## Guidelines

#### Initialization

[@benadyPhysicsaugmentedNeuralNetworks] suggests : instead of random initialization, initialize with known prior from a known constitutive model assumed close to the target one. It is performed by training first the model with the initial guess database $\{\hat{\varepsilon}, \hat{\psi}\}$ in a supervised way.  Link with EUCLID training for a more systematic training

#### Hyperparameters tuning

###### Tuning loss hyperparameters

The loss is of the form : $\mathcal{L} = \lambda_{data} \mathcal{L}_{data} + \lambda_{eq} \mathcal{L}_{eq} + \lambda_{dis} \mathcal{L}_{dis} + \lambda_{reg} \mathcal{L}_{regul}$ 

1. $\lambda_{data} \mathcal{L}_{data}$ : $\mathcal{L}_{data} \sim ||\varepsilon_{data} - \varepsilon_{sim}||^2$ with $\varepsilon_{data} \sim \hat{\varepsilon} \mathcal{N}(0, \sigma)$ ==> Morozov criterion states that $\lambda_{data} = \lambda' \frac{1}{n_{obs} \sigma^2}$ with $\frac{1}{n_{obs} \sigma^2} ||\varepsilon_{data} - \varepsilon_{sim}||^2 = 1$. Other option : if $\mathcal{L}_{data} < \tau \sigma$ with $\sigma$ the noise and $\tau$ a safety margin, between 1.01 and 1.1, then reduce the value of $\lambda_{data}$ . Otherwise, increase its value. cf [@benadyPhysicsaugmentedNeuralNetworks] . The value is generally only tuned at convergence since it is computationally expensive to tune it, learning rate is tuned first.
2. $\lambda_{phys} \mathcal{L}_{physics}$ : $\mathcal{L}_{physics} = ||div(\sigma) - f||^2$ 
3. $\lambda_{dis} \mathcal{L}_{dis}$ : \mathcal{L}_{dis}

Use GradNorm or the simpler Loss-Balanced Task Weighting : scale parameters so that all loss gradients are the same (equal to 1 to be simple). 
If bayesian framework, the losses are automatically adjusted with the likelihood maximization !

###### Learning rate

Learning rate can be adapted so that the algorthm does not convere too fast or too slow [@benadyPhysicsaugmentedNeuralNetworks]. If the algorithm converges after 1 step ==> $l_r$ is too small, gets increased. If the algorithm converges after n steps (4 for Benady) ==> $l_r$ is too big, gets reduced. a table is presented in the PhD thesis, tested a lot ==> should use it. When near convergence, the learning rate can only be reduced to avoid missing the point. (for history dependent, he just uses : if converges too fast, multiply by 100, if converges too slow, divide by 100). 

###### Softplus parameters

$$Softplus(x) = \frac{1}{\beta} ln(1+exp(\beta x))$$ 
Tune the value of $\beta$ during the initialization : depending on the discretization (number of affine functions, ie number of neurons), it seems a lower $\beta$ (1) would perform better for lower discretization (like 4 neurons), and a bigger $\beta$ (10) would perform better for higher discretizations (like 16 neurons).

###### Sparsification

Read [@fuhgExtremeSparsificationPhysicsaugmented2024], really interesting for sparsification. Also [@mccullochSparseRegressionLregularization2024] 
#### Pseudo-potential

A convex pseudo-potential allows to verify by construction the dissipation inequality : $A \dot{\alpha} \geq 0$  . Without it, you have to manually enforce the inequality, with (source : Habibou) : 
$$A^{nd} = \frac{\partial \psi}{\partial \alpha} \; , \; A^{nd}:\dot{\alpha} \geq 0$$
$$A^{nd} + A^{d} = 0 \; ; A^{nd} = \frac{\partial \psi}{\partial \alpha} \implies A^{d} = - \frac{\partial \psi}{\partial \alpha}$$
The last equation is very important : it only works if you assume no external force.
According to [@benadyPhysicsaugmentedNeuralNetworks], in the rate-independent case, representing the dissipation potential (indicator function ?) is not convenient, better represent the yield criterion instead.
However, some behaviours are not described by pseudo-potentials (should have the full list)

#### Variables

###### Strain

Total strain should never be used, as it is connected with the dissipative internal variables. Instead use the elastic strain as the main variable, and put the plastic strain in the (dissipative) internal variables [@masiNeuralIntegrationConstitutive2024] 

###### Deformation gradient

$\mathbf{C} = \mathbf{F^T F}$ should be used instead of $\mathbf{F}$ because of its material frame indifference [@lindenNeuralNetworksMeet2023] ? According to Habibou, better use $\mathbf{B} = \mathbf{F F^T}$ for large deformations ?

The couples are :
- Current configuration : $\mathbf{(B, \sigma)}$ : symmetric tensors in the current configuration
- Reference configuration : $\mathbf{(C, S)}$ : symmetric tensors in the reference configuration
- Hybrid : $\mathbf{(F, P)}$ : non-symmetric tensors. $\mathbf{F}$ is defined as the gradient of current config wrt ref coordinates, $\mathbf{P}$ is defined in the reference configuration but about current forces.

In my very humble opinion : it seems better to learn the constitutive law in an objective setting ? The couple $\mathbf{(B, \sigma)}$ can be used but is apparently computationally heavy due to tracking of all current configurations. The couple $\mathbf{(C, S)}$ seems to be a good option (I know it is too simple, where is the issue ?)

# Validation
1. Random steps (Technique of Masi / Stefanou)
2. Predefined load steps like in experiments (like in Thalkokaran / Benady)

Test different models with the same nb of parameters
