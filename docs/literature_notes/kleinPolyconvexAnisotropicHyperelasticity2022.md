---
Title: "Polyconvex anisotropic hyperelasticity with neural networks"
Year: '2022'
Journal: "Journal of the Mechanics and Physics of Solids"
Authors: " Klein Dominik K. , Fernández Mauricio , Martin Robert J. , Neff Patrizio , Weeger Oliver ,"
---
> [!Cite]
> 1. Klein, D. K., Fernández, M., Martin, R. J., Neff, P. & Weeger, O. Polyconvex anisotropic hyperelasticity with neural networks. _Journal of the Mechanics and Physics of Solids_ **159**, 104703 (2022).

>[!Synth]
>**Contribution**:: Nice description of polyconvexity, and material symmetrization
>
>**Related**:: [@kleinFiniteElectroelasticityPhysicsaugmented2022], [@lindenNeuralNetworksMeet2023]
>

>[!md]
> **FirstAuthor**:: Klein, Dominik K.  
> **Author**:: Fernández, Mauricio  
> **Author**:: Martin, Robert J.  
> **Author**:: Neff, Patrizio  
> **Author**:: Weeger, Oliver  
~    
> **Title**:: Polyconvex anisotropic hyperelasticity with neural networks  
> **Year**:: 2022   
> **Citekey**:: kleinPolyconvexAnisotropicHyperelasticity2022  
> **itemType**:: journalArticle  
> **Journal**:: *Journal of the Mechanics and Physics of Solids*  
> **Volume**:: 159   
> **Pages**:: 104703  
> **DOI**:: 10.1016/j.jmps.2021.104703    

### Tags

#Machine_learning 
#Constitutive_modeling 
#Data-driven_modeling 
#Anisotropic_hyperelasticity 
#Ellipticity 
#Input_convex_neural_networks 
#Invariants 
#Material_stability 
#Metamaterials 
#Nonlinear_elasticity 
#Parameter_identification 
#Polyconvexity 
#Soft_materials 
#Structural_tensors
> [!LINK] 
>
>  [Version acceptée](file:///home/clement/snap/zotero-snap/common/Zotero/storage/FUE43Y83/Klein%20et%20al.%20-%202022%20-%20Polyconvex%20anisotropic%20hyperelasticity%20with%20neural%20networks.pdf).

> [!Abstract]
>
> In the present work, two machine learning based constitutive models for finite deformations are proposed. Using input convex neural networks, the models are hyperelastic, anisotropic and fulfill the polyconvexity condition, which implies ellipticity and thus ensures material stability. The first constitutive model is based on a set of polyconvex, anisotropic and objective invariants. The second approach is formulated in terms of the deformation gradient, its cofactor and determinant, uses group symmetrization to fulfill the material symmetry condition, and data augmentation to fulfill objectivity approximately. The extension of the dataset for the data augmentation approach is based on mechanical considerations and does not require additional experimental or simulation data. The models are calibrated with highly challenging simulation data of cubic lattice metamaterials, including finite deformations and lattice instabilities. A moderate amount of calibration data is used, based on deformations which are commonly applied in experimental investigations. While the invariant-based model shows drawbacks for several deformation modes, the model based on the deformation gradient alone is able to reproduce and predict the effective material behavior very well and exhibits excellent generalization capabilities. In addition, the models are calibrated with transversely isotropic data, generated with an analytical polyconvex potential. For this case, both models show excellent results, demonstrating the straightforward applicability of the polyconvex neural network constitutive models to other symmetry groups.
>.
> 
# Notes

- Polyconvexity is purely a mathematical framework, ie a special case of quasiconvexity (which ensures ellipticity, ie material stability in numerical simulations) which is easier than quasiconvexity to check
- "polyconvexity imposes restrictions upon arbitrarily large strains that will never occur in actual experiments" ==> It imposes convexity in very large strains that will never occur, meaning it could be too restrictive to fit the data in the acceptable range of deformation. What about local convexity ?
	- Well : "the only real physical requirement is satisfaction of ellipticity in a compact set including the identity. But even this can be very challenging without polyconvexity" ==> They impose polyconvexity anyway
- Convexity in C does not mean ellipticity, and has no physical significance at all, since convexity in C doesn't imply convexity in F
- Strict objectivity may be too restrictive, especially for anisotropy. Assuming a compact set of F, is it reasonable to approximate objectivity within this set by data augmentation ?
- Stress-free ref config ==> $S = \frac{\partial W}{\partial F}$. Is it true in general ?
- Growth conditions : are they useful ? often considering extreme cases never reached. But could be useful for highly compressible materials
- Polyconvexity : $\delta \gamma \cdot D^2_\gamma \mathcal{P}(\gamma) \cdot \delta \gamma \geq 0 \; \forall \; \gamma, \delta \gamma$  with $\gamma = (F, Cof F, Det F) \in \mathbb{R}^{19}$ 
- Quasiconvexity (ellipticity) : $(a \otimes b) : D^2_F W(F) : (a \otimes b) \geq 0 \; \forall \; a, b \in \mathbb{R}^3$
- Only the principal elements of C are convex in F, the others are neither convex nor concave
- Invariant description : symmetry tensors descriptions found in the cited articles
- Model based on the polyconvexity only : can have material symmetrization. That also means the first hidden layer can just be convex, not nondecreasing (that means weights can be arbitrary). For infinite symmetry groups (like transverse isotropy or isotropy), a finite subgroup shows excellent agreement
	- Impossible (see [@lindenNeuralNetworksMeet2023] to be sure) to fulfill strict objectivity ==> use data augmentation. (in an unsupervised training, maybe perform data augmentation a posteriori in supervised training ?)
- Dataset CBShub
