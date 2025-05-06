
# Data preparation

##### Dilemma :
1. **Idea 1** : compute the relevant properties : cell size, number of cells, wall thickness, void ratio,... [@masiNeuralIntegrationConstitutive2024]
2. **Idea 2** : let the POD/AE provide us with the appropriate internal variables [@piunnoPODTANNApproachMultiscale2025] [@masiEvolutionTANNIdentification2023]
3. **Idea 3** : do a mix of both

To compute the relevant properties, it is important to first clean the data like in the article [@pengAutomatic3DImage2022] 

The idea of using POD developed in [@piunnoPODTANNApproachMultiscale2025] seems better than using an AE like in [@masiEvolutionTANNIdentification2023]. However, using predefined internal state variables like in [@masiNeuralIntegrationConstitutive2024] seems also promising, especially to understand the relationship between these properties and the stress-strain relationship. Like Idea 3 details it, a mix of both could be implemented.

Turns out [@piunnoPODTANNApproachMultiscale2025] use POD to compress predefined variables. In that case $[\varepsilon^e, \varepsilon^p, J_2]$ for plasticity.
[@flaschelConvexNeuralNetworks2025] use a predefined number of internal variables, but with no physical meaning to them. They have no information on the internal variables, BUT they use ... supervised learning.
:: 

Then : based on these properties (likely the S2 correlation which is simpler to calculate), find the **Statistically Representative Volume Element** (minimal voxel size where the statistical properties converge).

$$r_{SRVE} := \min \left \{ r \in \mathbb{R}_+, |S_2(r') - S_2^\infty| \leq \varepsilon, \forall r' \geq r \right \}$$

#### Adding noise

$X \sim \overline{X} \mathcal{N}(0, \sigma) , \sigma = \% \frac{\sum |u_{obs}|}{\text{nb of observed degrees of freedom}}$ with % the percentage of noise [@benadyPhysicsaugmentedNeuralNetworks] 

#### Denoising

Use algorithms like Kernel Ridge Regression [@thakolkaranCanKANCANs2025] or Savitzky-Golay [@flaschelAutomatedDiscoveryGeneralized2023] 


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

## Sampling points

Read about sampling techniques for the deformation / stress gradients :
- LATIN sampling
- Sobol sequences
- [@masiThermodynamicsbasedArtificialNeural2021a] : normal sampling of the deformation gradient
- Invariants-based sampling : [@fuhgPhysicsinformedDatadrivenIsotropic2022] develop a sampling based on invariants

Also read this paper : FE ANN : an efficient data-driven multiscale approach based on
physics-constrained neural networks and automated data mining, by Kalina et al. about automatic data mining

## Homogeneization

This is based on [@masiMultiscaleModelingInelastic2022a] : If you have a multiscale, complex material : the idea is to develop a digital twin of the microstructure. In their case, a complex truss of unit cells. Isolate the unit cell, learn a model over plenty of increments. Then, at the macroscale, homogeneize the trusses and replace the constitutive law by the trained model.

#### Idea for foams

Select the main parameters characterizing a foam (if the foam is built with a process, ig use the parameters influenced by processing like avg local density, size of pores, wall thickness, anisotropy ? etc. You could also use parameters that you want to study. Ex : I want to study the influence of wall thickness ==> select wall thickness). In case of anisotropy, one could use [[#Why not tensor-basis neural networks ?]] as defined in [@fuhgLearningHyperelasticAnisotropy2022] . **Use pICNNs** (partially ICNN) or ISNN [@jadoonInputSpecificNeural2025] because there is no convexity requirement on the parameters
Then : 
###### Supervised learning

1. Create digital twins (like my microstructure generator, or the article shared by Andrei) ;
2. Define the internal coordinates : [@masiMultiscaleModelingInelastic2022a] define $(\varepsilon, \sigma)$, [@masiNeuralIntegrationConstitutive2024] define $(\varepsilon^e, \varepsilon^p, \sigma)$, [@piunnoPODTANNApproachMultiscale2025] define $(\varepsilon^e, \varepsilon^p, J_2)$. Then use POD[@piunnoPODTANNApproachMultiscale2025]/AE[@masiEvolutionTANNIdentification2023] to compress them into latent variables. In case of changing parameters (foams : density, pore size, ...), they could also be defined as internal coordinates ? one could also define ISVs with these parameters as arguments ? ;
3. Then, train the neural network on simulations made with these microstructures ;
4. Then, at large scale (of Synchrotron for example), homogeneize the structure wrt the microscale parameters ;
5. Finally, perform FFT/FEM on the homogeneized macrostructure.

###### Unsupervised learning

1. Select the wanted parameters and homogeneize the (macroscale) sample wrt these parameters ;
2. Then, map the unit cells parameters with a metric and select the n unit cells which maximise the information on the parameters (like, assuming a gaussian decay on the extrapolation accuracy, select the right unit cells so that all over the parameter space you have $\geq k\%$ accuracy) ;
3. Find a way to define the ISVs, see discussion above in [[#Supervised learning]]. Since only total microscopic strain $\varepsilon$ is avaiable as an internal coordinate (+ parameters), the ISVs would be defined on them ;
4. Train the neural network with an unsupervised loss function as discussed in [[#Unsupervised learning]].
5. Finally, perform FFT/FEM on the homogeneized macrostructure.

## Microstructure generation or direct information ?

The question is the following : do we select local parameters per SRVE from the sample (density, pore size, etc) and generate digital twins to train the model on, or do we directly use data from the simulation (either unsupervised or supervised - via a learned FE or FFT model) ?
#### Microstructure generation

Generate artificial SRVE microstructures from parameters from data processing, like with my microstructure generator or the article of Andrei. Then train the model on the artificial microstructures and basta.
###### Advantages

1. Fast, clean (not noisy), converges fast
2. supervised ==> converges well
3. You can have whatever data you want with whatever increment, without new data

###### Problems

1. Imposes known behaviour of the base material
2. Not that easy to ensure the digital twin reproduces the behaviour of the real structure. Especially, the defects (thickness variability, imperfect connectivity, ...) may not be taken into account ==> Oversimplify reality
3. Model bias : if key mechanisms are not taken into account by the artificial microstructure, the NN won't learn them. Especially complex couplings
4. Maybe intractable to do 3D simulation ? May need to limit to 2D, which restrict phenomena. May need to use FFT, especially with composite voxels
5. The microscopic displacements data is lost. Now, is it problematic ? See article shared by Andrei about predicting bucling from generated artificial microstructure.

#### Direct information

Train the model on the direct information. Two ways of doing it : 

###### Direct image training

Take a SRVE. You only have access to local displacements, and the SRVE parameters. Then, you'll train a NN based on the ISVs from the internal coordinates. Question : how to perform unsupervised minimisation if the boundary conditions are all Dirichlet ??

**Advantages** :

1. Directly data-driven : no need for a base CL or microstructure model ==> Most general possible
2. Can capture all phenomena up to DVC precision
3. No need for compicated to obtain stress data
4. Can use large-scale, 3D data since no simulation is performed

**Problems** :

1. Noisy real data, sometimes incomplete
2. Harder to ensure homogeneization conditions ==> Likely have to approximate it 
3. Data limited to experiments with simple loading
4. Real local stress field hard to obtain, unless base material CL is known (and need to perform simulation)
5. Complex unsupervised optimization

###### Microstructure simulation

Take a SRVE. Clean, filter, enhance and repair the image they way [@pengAutomatic3DImage2022] do it. You may need to go 2D. 
Then, if using FFT directly use the SRVE as the vtk (or homogeneize it in subvolumes if too big dimension). if using FEM, mesh the data and use the transformation in [@pengAutomatic3DImage2022] to compare node displacements and DVC displacements.
Using the base material as CL, you'll perform the mechanical simulation and train your NN on the data (supervised). 

**Advantages** :

1. Use true SRVE topology. Assuming base material CL is known (not too hard), ensures reliable stress labels for good convergence and approximation
2. Clean labels, without noise. Useful for good prediction
3. Can learn local strain and stress fields, useful for local buckling/localization phenomena
4. Can have whatever data with whatever increment without the need for more data

**Problems** :

1. Heavy pre-processing (cleaning, denoising, segmentation, and especially repairing and meshing)
2. Simulations with real topology can be REALLY heavy. Likely need to do 2D simulations. FFT might accelerate things (especially with composite voxels)
3. Still needs base material CL, not necessarily well known

## Learning type

#### Supervised learning

Using the loss on the free energy $\psi$ or the stress-strain couples $(\varepsilon, \sigma)^{node}$ is relatively easy. See discussions of [@piunnoPODTANNApproachMultiscale2025] and in [[#Tuning loss hyperparameters]] on how to properly define the loss and how to normalize the different losses wrt noise etc.

#### Unsupervised learning 

A bit more complex. Here, **I restrict to FEM losses** because none of the works I found was doing FFT. But, it could be extended (ask Manas ?). Most of them are discussed in [@rouxOptimalProcedureIdentification2020], with interesting discussions on sensitivity. [@flaschelAutomatedDiscoveryGeneralized2023] and [@thakolkaranCanKANCANs2025] talk about the variational loss, that one calls EG and the other VFM.. ([@rouxOptimalProcedureIdentification2020] says it's VFM)

###### FEMU losses

The "best" losses in theory, being directly measured in each node. FEMU-F is the most common one, working on the strain field.
**Problem**s : It's slower than my grandma. FEMU-F also needs full field measurements. It also does not account for uncertainties, but bayesian framework surely can account for it.
**Partial solution** : FEMU-U (see papers in [@zembraUsePhysicsaugmentedNeural2023]) allows to work on incomplete measurements. 

###### Equilibrium gap method

Introduced by Claire et al., focuses on the gap between the learnt stress field and a physical one. It uses the variational formulation to find the gap from the strain field, without the need of the stress field. See [@flaschelAutomatedDiscoveryGeneralized2023] for implementation. Thakolkaran made a bayesian extension.
**Problem** : It learns to satisfy equilibrium, not to satisfy the constitutive relation.

###### mCRE method

Considers different values with a different level of trust. Extensively discussed in [@nguyenMCREbasedParameterIdentification2022], CRE is directly the error on the constitutive relation error, by comparing the fields to admissible fields. mCRE is the extension with a FEMU loss to enable the optimisation of the constitutive relation itself. [@nguyenMCREbasedParameterIdentification2022] couple it with the bayesian framework discussed in [@rouxOptimalProcedureIdentification2020] to make a rigirous uncertainty quantification and prevent learning losses. It also does not need to rely on full-field. [@benadyPhysicsaugmentedNeuralNetworks] extended it to AI model. The main advantage of mCRE is that the loss is directly related to the neural network itself !
**Problem** : it is comparatively much slower than the EG method.

###### Virtual Fields method

Good question.... Depends a lot on the virtual fields ofc. [@thakolkaranCanKANCANs2025] say they use the VFM method (Euclid method) while in EUCLID [@flaschelAutomatedDiscoveryGeneralized2023] they say they use EG method...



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

[@benadyPhysicsaugmentedNeuralNetworks] suggest only one layer, and no passthrough layer, see thesis for implementation. Biases should be uniformly distributed and **fixed** in the validity domain range ==> prevents "drift" collapsing the input space, enforces expressivity, reduces complexity (divergence), etc. ? 

About weights between layers (which have to be positive), As'ad (2022) use the softplus function. Problem of sparsification reported in [@flaschelConvexNeuralNetworks2025] : $W^+ = f(W^{aux}) = 0 \iff W^{aux} \rightarrow - \infty$ . They use the abs smooth function : $$g(x) = \sqrt{x^2 + \gamma^2} \, - \gamma$$ with $\gamma = 0.1$ so that $W^+ = g(W^{aux}) = 0 \iff W^{aux} = 0$ 


See  [[#Why not tensor-basis neural networks ?]] for a discussion about tensor invariants and polyconvexity, especially about **how to define the strain inputs**.

###### Polyconvexity and quasiconvexity (ellipticity)

Polyconvexity : $\delta \gamma \cdot D^2_\gamma \mathcal{P}(\gamma) \cdot \delta \gamma \geq 0 \; \forall \; \gamma, \delta \gamma$  with $\gamma = (F, Cof F, Det F) \in \mathbb{R}^{19}$ 

Quasiconvexity (ellipticity) : $(a \otimes b) : D^2_F W(F) : (a \otimes b) \geq 0 \; \forall \; a, b \in \mathbb{R}^3$

Precisely, "quasiconvexity guarantees rank-one convexity and thus finally guarantees that the Euler equations of the associated functional are elliptic"

Quasiconvexity ensures material stability in simulations. Tho almost impossible to do in practice. Hence a special case is polyconvexity, which means convexity wrt to values of F. These values not necessarily being convex in F, it ensures that it is not strictly convex while ensuring stability. However, it may still be too restrictive, see again [[#Why not tensor-basis neural networks ?]]. 

Use Softplus function (detailed in [@benadyPhysicsaugmentedNeuralNetworks]), tune the $\beta$ hyperparam with the supervised initialisation (see more in [[#Guidelines]]) ? See also [@flaschelConvexNeuralNetworks2025]

See ICKANS [@thakolkaranCanKANCANs2025] for Input-convex KANs. Very interesting read, they use convex B-splines, extended to linear for outside of the range. They also use the VFM method for unsupervised learning. According to Benady, it seems very interesting to implement it.

Advantages of the implementation of Benady : for extrapolation, weights far from the database are never updated ==> predict the initialized supervised model (assuming initialized in a sufficiently large interval)

## Maybe use neural integration instead of incremental formulation ?

See [@masiNeuralIntegrationConstitutive2024] for the idea for the history-dependent computation.

## Why not tensor-basis neural networks ?

Interesting to use tensor invariants instead as inputs. The main advantage is to remove the non-objectivity of the deformation tensor $\mathbf{F}$. The article Kalina et al 2025, Neural networks meet anisotropic hyperelasticity ... is the state-of-the art model about it

**Drawback** : according to Aymane, material-based invariants like $\mathbf{C}, I_1/I_2/I_3$ could limit the expressivity of, for example, non-symmetric shear ($\gamma_{21} \neq \gamma_{12}$). This is not the case for polar decomposition which keeps non-objectivity as a distinct angular parameter. This is also considered in [@kleinPolyconvexAnisotropicHyperelasticity2022] : an objective decomposition (via invariants, or via using C) loses information that the decompositionwith F doesn't lose. However, it could be acceptable to learn it by data, given there exists in the general case no CL which fulfills all physical requirements. 

**Important** : objectivity may be complicated, or impossible to ensure as there may be no way to define a constitutive law which checks objectivity, polyconvexity, growth conditions, ... ... [@kleinPolyconvexAnisotropicHyperelasticity2022] shows objectivity can be well approximated by dataset rotation, after training the NN on non-rotated dataset.

#### IMPORTANT : convexity of invariants

The fact a function is convex wrt to the invariants of a tensor does **NOT** mean it is convex wrt the tensor itself, see discussion in [@lindenNeuralNetworksMeet2023] . [@thakolkaranCanKANCANs2025] links an interesting paper about it too, and defines isotropic invariants polyconvex in F.
That means you should ALWAYS check the convexity of the invariants wrt to the tensor when defining them. 

**Important** : the invariants are effectively the first layer. The first layer has to be convex, the next layers have to be convex _and nondecreasing_. That means the activatoin functions have to be convex and nondecreasing. [@lindenNeuralNetworksMeet2023] (but if using polyconvexity arguments as invariants).

Some material symmetries make polyconvex energy impossible, especially in multiphysics [@kleinFiniteElectroelasticityPhysicsaugmented2022] 
## .

Without objectivity description, one **should** use rotated loadings to "teach" objectivity to the NN.

Papers [@linkaNewFamilyConstitutive2023],  [@fuhgLearningHyperelasticAnisotropy2022] and [@lindenNeuralNetworksMeet2023] define the invariants as the symmetries of the material.
Paper [@loiseauFormulationAnisotropicDamage2023] defines the polar decomposition of a generic symmetric 2x2 tensor (can be extended to non-symmetric. 

###### Symmetry-based invariants
[@fuhgLearningHyperelasticAnisotropy2022] uses a regular (polyconvex) NN, invariants allows independence from frame and a simpler representation ? [@linkaNewFamilyConstitutive2023] also use a special set of convex activation functions. [@lindenNeuralNetworksMeet2023] rigorously uses polyconvex settings. [@kleinPolyconvexAnisotropicHyperelasticity2022] links articles which detail the symmetry invariants. Maybe it's not suited for complex non-linearity like history dependence, seems limited to hyperelasticity ?
Important too, [@kleinPolyconvexAnisotropicHyperelasticity2022] explains only the diagonal components of $\mathbf{C}$ are convex in $\mathbf{F}$, not the others. So **a direct description with C makes no sense if using convex neural networks**

**Important** : if using $J = det(\mathbf{F})$ as an invariant, J is an argument of polyconvexity thus doesn't need to fulfill convexity criteria. **That means the activation function only needs to be convex, not nondecreasing**. [@lindenNeuralNetworksMeet2023] takes care of that by adding another invariant $\mathcal{I}_3^* = -2J$ . The issue is that it adds another invariant, hence more complex behaviours. [@jadoonInputSpecificNeural2025] solve this issue by introducing different conditions on different inputs. Hence, if having $$(\mathcal{I}_1, \mathcal{I}_2, \mathcal{I}_3) = (tr(\mathbf{C}), tr(Cof \mathbf{C}), J=det\mathbf{F})$$
one can define the layers of $\mathcal{I}_1$ and $\mathcal{I}_2$ to be convex and monotically increasing, while solely requiring the layers of $\mathcal{I}_3$ to be convex. This allows to reduce the number of invariants and trainable weights.

[@lindenNeuralNetworksMeet2023] also provides tips in Annex to ensure positive definition of the energy.

Note : [@kleinPolyconvexAnisotropicHyperelasticity2022] shows there are groups without a full description by invariants which is objective, like random materials (3d printed for example)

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
**PROBLEM** : probablement pas convexe ni polyconvexe dans F (typiquement, l'angle $\theta$...)
###### Material symmetrization

If not using symmetry-based invariants, it is still possible to ensure material symmetry using material symmetrization [@kleinPolyconvexAnisotropicHyperelasticity2022] .  With $Q \in \mathcal{O}(3)$, the idea is quite simple : the potentials are averaged potentials $$\psi^{\mathcal{G}} (\mathbf{F}) = \frac{1}{\#(\mathcal{G})} \sum_{\mathbf{Q} \in \mathcal{G}} \psi(\mathbf{FQ})$$
In the polyconvexity framework, it can be written : $$W = \frac{1}{\#(\mathcal{G})} \sum_{\mathbf{Q} \in \mathcal{G}} \mathcal{P}_0 (\mathbf{FQ}, det(\mathbf{Q}) \mathbf{Q} Cof (\mathbf{F}) , det(\mathbf{Q})det (\mathbf{F}) ; p) + W_{vol}$$
with $\mathcal{P}_0 (x ; p)$ the free energy ouput of the ICNN with parameters $p$, and $W_{vol}$ the volumetric growth conditions.

According to Habibou, invariants can be suited to describe also history-dependent behaviours, since they impose no conditions on the ISVs.

## Normalization and growth conditions

They are defined as such : 

###### Normalization condition

$$\psi(\mathbf{F = I}) = 0 \; \; and \; \; \mathbf{P}(\mathbf{F = I}) = \mathbf{0}$$
One must be careful to design convex normalization conditions, ie not like [@thakolkaranNNEUCLIDDeeplearningHyperelasticity2022]. It is discussed in [@lindenNeuralNetworksMeet2023], and [@thakolkaranCanKANCANs2025] seem to implement convex normalization. SInce strain energy should increase in case of deformation from a stress-free state, it follows that : $$\psi(\mathbf{F}) \geq 0$$
###### Growth condition

$$\psi \rightarrow \infty \; \; if \; \; J = det(\mathbf{F}) \rightarrow 0^+ \; \; and \; \; J \rightarrow \infty$$
as defined in [@lindenNeuralNetworksMeet2023]. They use the additional term : $$\psi^{growth} = \left( J + \frac{1}{J} -2 \right)^2$$
Note : this may be useless if no extreme deformation is used. It may be overrestrictive. However, in the case of highly compressible materials it seems important.

## Use transfer learning

Make a big model able to predict plenty of stuff, then specialize it on the limited data you have
- Pretrained weights ==> Should converge faster

Use the idea developed in [[#Additive EUCLID - NN model]] : have a database of known behaviours, fit it first, then train the NN on it as weight initialization. maybe add some gaussian / uniform noise on them to prevent joint training of the weights ?
## Loss function

Defined in the boundary value problem. Using Newton algorithm (or BFGS/LBFGS) wasn't convincing in [@benadyPhysicsaugmentedNeuralNetworks] even for shallow networks because of the fact a loss function is never strictly convex everywhere. Should it implement the appropriate Mahalanobis distance [@rouxOptimalProcedureIdentification2020] ? It is the case when the CL parameters are fixed but what about when they are not ? 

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
3. $\lambda_{dis} \mathcal{L}_{dis}$ : $\mathcal{L}_{dis}$ 

Use GradNorm or the simpler Loss-Balanced Task Weighting : scale parameters so that all loss gradients are the same (equal to 1 to be simple). 
If bayesian framework, the losses are automatically adjusted with the likelihood maximization !

###### Learning rate

Learning rate can be adapted so that the algorthm does not convere too fast or too slow [@benadyPhysicsaugmentedNeuralNetworks]. If the algorithm converges after 1 step ==> $l_r$ is too small, gets increased. If the algorithm converges after n steps (4 for Benady) ==> $l_r$ is too big, gets reduced. a table is presented in the PhD thesis, tested a lot ==> should use it. When near convergence, the learning rate can only be reduced to avoid missing the point. (for history dependent, he just uses : if converges too fast, multiply by 100, if converges too slow, divide by 100). 
[@flaschelConvexNeuralNetworks2025] use the implemented $ReduceLROnPlateau$ function of Pytorch to do the following : if after a patience (5 iterations) the loss doesn't decrease ==> reduce learning rate (by a factor $\frac{2}{3}$ for them)

###### Softplus parameters

$$Softplus(x) = \frac{1}{\beta} ln(1+exp(\beta x))$$ 
Tune the value of $\beta$ during the initialization : depending on the discretization (number of affine functions, ie number of neurons), it seems a lower $\beta$ (1) would perform better for lower discretization (like 4 neurons), and a bigger $\beta$ (10) would perform better for higher discretizations (like 16 neurons).

[@flaschelConvexNeuralNetworks2025] use the softplus squared function : $$Softplus^2(x) = \left[ \frac{1}{\beta^2} ln(1+exp(\beta^2 x))  \right]^2$$
They fix the value of $\beta = 15$ . According to them, As'ad (2022) considers $\beta$ as a trainable param, but they didn't notice any improvement.
###### Sparsification

Read [@fuhgExtremeSparsificationPhysicsaugmented2024], really interesting for sparsification. Also [@mccullochSparseRegressionLregularization2024] 
#### Pseudo-potential

A convex pseudo-potential allows to verify by construction the dissipation inequality : $A \dot{\alpha} \geq 0$  . Without it, you have to manually enforce the inequality, with (source : Habibou) : 
$$A^{nd} = \frac{\partial \psi}{\partial \alpha} \; , \; A^{nd}:\dot{\alpha} \geq 0$$
$$A^{nd} + A^{d} = 0 \; ; A^{nd} = \frac{\partial \psi}{\partial \alpha} \implies A^{d} = - \frac{\partial \psi}{\partial \alpha}$$
The last equation is very important : it only works if you assume no external force.
According to [@benadyPhysicsaugmentedNeuralNetworks], in the rate-independent case, representing the dissipation potential (indicator function ?) is not convenient, better represent the yield criterion instead.
However, some behaviours are not described by pseudo-potentials (should have the full list)

An Onsagerian conductivity equation, with $$\dot{\alpha} = \mathbf{L} \partial_{\alpha} \psi(F, \theta, \alpha) $$ with $\mathbf{L}$ a positive definite matrix, would also validate the dissipation equation without requiring a dissipation pseudo-potential. Apparently, according to the book of Habibou, pseudo-potentials are a generalization of Onsagerian equations with the hypothesis of normality everywhere.
However, according to [@masiEvolutionTANNIdentification2023], this is not general enough.

[@flaschelConvexNeuralNetworks2025] show that the internal variables shouldn't matter that much as different internal variables - and different potentials then - can have the exact same stress-strain evolution. They still learn them tho, and find a mapping between them and the "true" ISV. 
[@ladevezeDatadrivenMaterialModeling2024] find a normal mapping for ISVs which allows to write $$\mathbf{\tilde{X}} = \mathbf{I \tilde{Y}}$$ so the ISV and its dual force are equal.
[@piunnoPODTANNApproachMultiscale2025] kind of discards the internal variables - they are taken into account, but only their dissipation is checked - because of it.

As told in [[#Data preparation]], [@flaschelConvexNeuralNetworks2025] use n unknown variables in a supervised setting, in a supervised setting. [@piunnoPODTANNApproachMultiscale2025] determine their internal variables from the supervised learning, and use POD to compress them into much less data. [@benadyPhysicsaugmentedNeuralNetworks] learns a specific part of the energy with their neural network (for example, learning the type of hardening only).
Idea : with a predefined model, come as close as possible to the reality (unsupervised with mCRE or equilibrium gap for example). That means all variables are predefined. Then, activate the neural network. Either use the same number of variables (or more). Learn the model first in a supervised setting, then try to learn the reality.
 

#### Variables

According to [@kleinFiniteElectroelasticityPhysicsaugmented2022], it is good to adimensionalize the equations, so that derivatives are not too different between each other. This is especially true in multiphysics, idk if important otherwise. Also, it normalization enough ?

###### Strain

According to [@masiNeuralIntegrationConstitutive2024], total strain should never be used, as it is connected with the dissipative internal variables. Instead use the elastic strain as the main variable, and put the plastic strain in the (dissipative) internal variables.
According to [@masiEvolutionTANNIdentification2023], however, (same author lul), "our target is to develop a data-driven constitutive modeling approach that is general enough to describe the largest range of materials, without requiring the decomposition of the deformation gradient, or its rate of change, into an elastic and a plastic part."
And in [@piunnoPODTANNApproachMultiscale2025], they don't decompose it in the NN, but the internal variables are POD of decomposed strains...

###### Deformation gradient

$\mathbf{C} = \mathbf{F^T F}$ should be used instead of $\mathbf{F}$ because of its material frame indifference [@lindenNeuralNetworksMeet2023] ? According to [@lindenNeuralNetworksMeet2023], a NN mapping $\mathbf{F}$ to $\mathbf{P}$ or $\mathbf{\psi}$ directly does not ensure $\mathbf{\sigma} = \mathbf{\sigma}^T$ . Is it bad ? It may be able to learn Cosserat models for foams typically.
According to Habibou, better use $\mathbf{B} = \mathbf{F F^T}$ for large deformations ? They use the invariants of $\mathbf{C}$ in hyperelasticity so...
formulating the hyperelastic potential in terms of invariants of the right Cauchy–Green tensor implies symmetry of the Cauchy stress tensor σ, which ensures the conservation of angular momentum [@lindenNeuralNetworksMeet2023]


The couples are :
- Current configuration : $\mathbf{(B, \sigma)}$ : symmetric tensors in the current configuration
- Reference configuration : $\mathbf{(C, S)}$ : symmetric tensors in the reference configuration
- Hybrid : $\mathbf{(F, P)}$ : non-symmetric tensors. $\mathbf{F}$ is defined as the gradient of current config wrt ref coordinates, $\mathbf{P}$ is defined in the reference configuration but about current forces.

In my very humble opinion : it seems better to learn the constitutive law in an objective setting ? The couple $\mathbf{(B, \sigma)}$ can be used but is apparently computationally heavy due to tracking of all current configurations. The couple $\mathbf{(C, S)}$ seems to be a good option (I know it is too simple, where is the issue ?)

[@thakolkaranNNEUCLIDDeeplearningHyperelasticity2022] use the Green-Lagrange tensor (equivalent of $\mathbf{C}$) : $W(\mathbf{E})$ . Apparently, $\mathbf{E}$ is not fully but only locally convex in $\mathbf{F}$, which is enough for stability ? (not necessarily good for high compression, + [@thakolkaranCanKANCANs2025] use the same tensor but with fully polyconvex invariants)

# Validation
1. Random steps (Technique of Masi / Stefanou) [@piunnoPODTANNApproachMultiscale2025] [@masiEvolutionTANNIdentification2023]
2. Predefined load steps like in experiments (like in Thalkokaran / Benady) [@flaschelConvexNeuralNetworks2025] [@benadyPhysicsaugmentedNeuralNetworks]

Test different models with the same nb of parameters [@benadyPhysicsaugmentedNeuralNetworks]
Use goodness-of-fit R²

To generate artificial data, see Euclid [@thakolkaranNNEUCLIDDeeplearningHyperelasticity2022] [@flaschelConvexNeuralNetworks2025] [@flaschelAutomatedDiscoveryGeneralized2023] [@thakolkaranCanKANCANs2025] , and Arruda-Boyce and Isahara benchmark (defined in [@thakolkaranNNEUCLIDDeeplearningHyperelasticity2022] and [@thakolkaranCanKANCANs2025])

Datasets are available in CSBhub [@kleinPolyconvexAnisotropicHyperelasticity2022] 