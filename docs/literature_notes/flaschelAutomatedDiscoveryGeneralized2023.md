---
Title: "Automated discovery of generalized standard material models with EUCLID"
Year: '2023'
Journal: "Computer Methods in Applied Mechanics and Engineering"
Authors: " Flaschel Moritz , Kumar Siddhant , De Lorenzis Laura ,"
---
> [!Cite] 1. Flaschel, M., Kumar, S. & De Lorenzis, L. Automated discovery of generalized standard material models with EUCLID. _Computer Methods in Applied Mechanics and Engineering_ **405**, 115867 (2023).

>[!Synth]
>**Contribution**:: Uses the EUCLID framework to automatically discover a model of the behaviour of GSM
>
>**Related**:: [@masiThermodynamicsbasedArtificialNeural2021a] [@flaschelConvexNeuralNetworks2025] [@piunnoPODTANNApproachMultiscale2025] [@masiEvolutionTANNIdentification2023] [@masiMultiscaleModelingInelastic2022a] [@fuhgReviewDataDrivenConstitutive2024]
>

>[!md]
> **FirstAuthor**:: Flaschel, Moritz  
> **Author**:: Kumar, Siddhant  
> **Author**:: De Lorenzis, Laura  
~    
> **Title**:: Automated discovery of generalized standard material models with EUCLID  
> **Year**:: 2023   
> **Citekey**:: flaschelAutomatedDiscoveryGeneralized2023  
> **itemType**:: journalArticle  
> **Journal**:: *Computer Methods in Applied Mechanics and Engineering*  
> **Volume**:: 405   
> **Pages**:: 115867  
> **DOI**:: 10.1016/j.cma.2022.115867    

### Tags

#Constitutive_models 
#Generalized_standard_materials 
#Interpretable_models 
#Inverse_problems 
#Sparse_regression 
#Unsupervised_learning
> [!LINK] 
>
>  [Texte intégral](file:///home/clement/snap/zotero-snap/common/Zotero/storage/MLXIK2ZW/Flaschel%20et%20al.%20-%202023%20-%20Automated%20discovery%20of%20generalized%20standard%20material%20models%20with%20EUCLID.pdf).

> [!Abstract]
>
> We extend the scope of our recently developed approach for unsupervised automated discovery of material laws (denoted as EUCLID) to the general case of a material belonging to an unknown class of constitutive behavior. To this end, we leverage the theory of generalized standard materials, which encompasses a plethora of important constitutive classes including elasticity, viscosity, plasticity and arbitrary combinations thereof. We show that, based only on full-field kinematic measurements and net reaction forces, EUCLID is able to automatically discover the two scalar thermodynamic potentials, namely, the Helmholtz free energy and the dissipation potential, which completely define the behavior of generalized standard materials. The a priori enforced constraint of convexity on these potentials guarantees by construction stability and thermodynamic consistency of the discovered model; balance of linear momentum acts as a fundamental constraint to replace the availability of stress–strain labeled pairs; sparsity promoting regularization enables the automatic selection of a small subset from a possibly large number of candidate model features and thus leads to a parsimonious, i.e., simple and interpretable, model. Importantly, since model features go hand in hand with the correspondingly active internal variables, sparse regression automatically induces a parsimonious selection of the few internal variables needed for an accurate but simple description of the material behavior. A fully automatic procedure leads to the selection of the hyperparameter controlling the weight of the sparsity promoting regularization term, in order to strike a user-defined balance between model accuracy and simplicity. By testing the method on synthetic data including artificial noise, we demonstrate that EUCLID is able to automatically discover the true hidden material model from a large catalogue of constitutive classes, including elasticity, viscoelasticity, elastoplasticity, viscoplasticity, isotropic and kinematic hardening.
>.
> 
# Notes

- Uses Generalized standard model framework to automatically model constitutive laws
- Learns the free energy $\psi$ and the dissipation potential $\phi$ ==> Automatically respects thermodynamics
- $\psi$ and $\phi$ are convex (weakly convex for $\phi$)
- Uses known libraries (maxwell, etc) repeated n times to find closest theoretical model
- Necessarily interpretable, since it finds a theoretical model
- Manually computes derivatives ==> Can manage non smooth functions
- **Only need boundary conditions and strain map from DIC by minimizing linear momentum balance**
- Uses $\ell_1$ regularization to promote sparsity
- **By choosing a complex microstructure (ellipses) ==> diverse strain map to efficiently learn CLs for all strain paths**
- High expressivity due to complex library
##### Assumptions
- Interpolated in the library ==> Can only model effects in the library
- Strain rate independent dissipation potential

##### Limitations
- Can only find CLs in the library
- Cannot model highly independent 
- Need to manually compute derivatives 

# Annotations%% begin annotations %%


%% end annotations %%

%% Import Date: 2025-04-04T13:59:22.138+02:00 %%
