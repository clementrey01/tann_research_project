---
Title: "Thermodynamics-based Artificial Neural Networks for constitutive modeling"
Year: '2021'
Journal: "Journal of the Mechanics and Physics of Solids"
Authors: " Masi Filippo , Stefanou Ioannis , Vannucci Paolo , Maffi-Berthier Victor ,"
---
> [!Cite]
> 1. Masi, F., Stefanou, I., Vannucci, P. & Maffi-Berthier, V. Thermodynamics-based Artificial Neural Networks for constitutive modeling. _Journal of the Mechanics and Physics of Solids_ **147**, 104277 (2021).

>[!Synth]
>**Contribution**:: Introduces the TANN, which learns the thermodynamic potential
>
>**Related**:: [@fuhgReviewDataDrivenConstitutive2024] [@masiEvolutionTANNIdentification2023] [@masiMultiscaleModelingInelastic2022a] [@flaschelConvexNeuralNetworks2025] [@flaschelAutomatedDiscoveryGeneralized2023]
>

>[!md]
> **FirstAuthor**:: Masi, Filippo  
> **Author**:: Stefanou, Ioannis  
> **Author**:: Vannucci, Paolo  
> **Author**:: Maffi-Berthier, Victor  
~    
> **Title**:: Thermodynamics-based Artificial Neural Networks for constitutive modeling  
> **Year**:: 2021   
> **Citekey**:: masiThermodynamicsbasedArtificialNeural2021a  
> **itemType**:: journalArticle  
> **Journal**:: *Journal of the Mechanics and Physics of Solids*  
> **Volume**:: 147   
> **Pages**:: 104277  
> **DOI**:: 10.1016/j.jmps.2020.104277    

### Tags

#Machine_learning 
#Thermodynamics 
#Artificial_neural_network 
#Constitutive_model 
#Data-driven_modeling
> [!LINK] 
>
>  [Version soumise](file:///home/clement/snap/zotero-snap/common/Zotero/storage/AQFLEJEJ/Masi%20et%20al.%20-%202021%20-%20Thermodynamics-based%20Artificial%20Neural%20Networks%20for%20constitutive%20modeling.pdf).

> [!Abstract]
>
> Machine Learning methods and, in particular, Artificial Neural Networks (ANNs) have demonstrated promising capabilities in material constitutive modeling. One of the main drawbacks of such approaches is the lack of a rigorous frame based on the laws of physics. This may render physically inconsistent the predictions of a trained network, which can be even dangerous for real applications. Here we propose a new class of data-driven, physics-based, neural networks for constitutive modeling of strain rate independent processes at the material point level, which we define as Thermodynamics-based Artificial Neural Networks (TANNs). The two basic principles of thermodynamics are encoded in the network’s architecture by taking advantage of automatic differentiation to compute the numerical derivatives of a network with respect to its inputs. In this way, derivatives of the free-energy, the dissipation rate and their relation with the stress and internal state variables are hardwired in the architecture of TANNs. Consequently, our approach does not have to identify the underlying pattern of thermodynamic laws during training, reducing the need of large data-sets. Moreover the training is more efficient and robust, and the predictions more accurate. Finally and more important, the predictions remain thermodynamically consistent, even for unseen data. Based on these features, TANNs are a starting point for data-driven, physics-based constitutive modeling with neural networks. We demonstrate the wide applicability of TANNs for modeling elasto-plastic materials, using both hyper- and hypo-plasticity models. Strain hardening and softening are also considered for the hyper-plastic scenario. Detailed comparisons show that the predictions of TANNs outperform those of standard ANNs. Finally, we demonstrate that the implementation of the laws of thermodynamics confers to TANNs high robustness in the presence of noise in the training data, compared to standard approaches. TANNs’ architecture is general, enabling applications to materials with different or more complex behavior, without any modification.
>.
> 
# Notes

- Learns based on the thermodynamic laws of physics
	- Learns the free energy with a classical ANN (no restriction)
	- the thermodynamic forces are derived with stric thermodynamic laws from free energy
	- ==> Whatever the free energy is, the predictions stay consistent with thermodynamics
	- Learns internal variables ==> Can model irreversible processes
- Reduces the need of a large dataset to compute CLs 
- Can model multiscale phenomena without the need of multiscale simulation
- more stable with noisy data (cuz consisten with thermodynamics)
- Learning a scalar (helmholz energy ==> efficient)
- Learn directly the kinematic internal variables ==> Fast
- **Dissipation potential is implicitely defined ==> No assumptions, automatically discovered by learning the data** 
- $\frac{d \sigma}{d}

- Data generated randomly, without a prescribed loading path
- Initial state, increments are randomly generated from normal distribution
- Loss function : Mean Absolute Error (constant error whatever the value of f(x))
- Weights are regularized for the different quantities ==> Avoids vanishing gradients

##### Assumptions

- Strain rate independent processes at the material point level
- Automatic differentiation ==> Smooth energy (it's the case)
- Ziegler's orthogonality condition (orthogonality of dissipation rates)
##### Limits

- **Dissipation potential is implicit ==> Its properties are not ensured outside the training range**
- Requires activation functions whose second derivative doesn't vanish
- Need for two additional scalar functoins in the training dataset (free energy and dissipation rate) (not necessary, see other TANN and GSMN/EUCLID articles)
- Kinematic internal variables are found incrementally ==> Doesn't learn a PDE / a potential ==> Less generalizable (see eTANN or GSMN/EUCLID)
- Not very interpretable to find a mathematical model (but is it a limit ?)

# Annotations%% begin annotations %%



### Imported: 2025-04-04 1:16 pm



<mark style="background-color: #ff6666">Quote</mark>
> for input variables outside the training range, the predictions of the network become less accurate.

<mark style="background-color: #5fb236">Quote</mark>
> the predictions are always thermodynamically consistent.

<mark style="background-color: #5fb236">Quote</mark>
> the quantities of primary interest, such as the stress, the internal state variable, and the energy are in extremely good agreement with the reference model. The same stands also for the dissipation rate.

<mark style="background-color: #5fb236">Quote</mark>
> TANN successfully predicts the Jacobian, i.e., ∂σ  ∂ , in very good agreement with the reference model. This is true even when the error in the stress prediction is not negligible.

<mark style="background-color: #ff6666">Quote</mark>
> in the computation of the mean and deviatoric stress, from the principal stress components,TANN gives relatively higher errors, but still much lower when compared with those of ANN

<mark style="background-color: #2ea8e5">Quote</mark>
> The performance of TANN in predicting p and q can be further improved by small modifications to include these invariants as outputs

<mark style="background-color: #5fb236">Quote</mark>
> quadratic convergence in implicit formulations can be preserved, reducing the calculation cost.


%% end annotations %%

%% Import Date: 2025-04-04T13:16:57.312+02:00 %%
