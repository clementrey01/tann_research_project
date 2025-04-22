---
Title: "Neural networks meet hyperelasticity: A guide to enforcing physics"
Year: '2023'
Journal: "Journal of the Mechanics and Physics of Solids"
Authors: " Linden Lennart , Klein Dominik K. , Kalina Karl A. , Brummund Jörg , Weeger Oliver , Kästner Markus ,"
---
> [!Cite]
> 1. Linden, L. _et al._ Neural networks meet hyperelasticity: A guide to enforcing physics. _Journal of the Mechanics and Physics of Solids_ **179**, 105363 (2023).

>[!Synth]
>**Contribution**:: Defines very rigorously polyconvexity in hyperelasticity
>
>**Related**:: [@linkaNewFamilyConstitutive2023], [@fuhgLearningHyperelasticAnisotropy2022]
>

>[!md]
> **FirstAuthor**:: Linden, Lennart  
> **Author**:: Klein, Dominik K.  
> **Author**:: Kalina, Karl A.  
> **Author**:: Brummund, Jörg  
> **Author**:: Weeger, Oliver  
> **Author**:: Kästner, Markus  
~    
> **Title**:: Neural networks meet hyperelasticity: A guide to enforcing physics  
> **Year**:: 2023   
> **Citekey**:: lindenNeuralNetworksMeet2023  
> **itemType**:: journalArticle  
> **Journal**:: *Journal of the Mechanics and Physics of Solids*  
> **Volume**:: 179   
> **Pages**:: 105363  
> **DOI**:: 10.1016/j.jmps.2023.105363    

### Tags

#Anisotropy 
#Constitutive_modeling 
#Finite_element_simulation 
#Hyperelasticity 
#Normalization 
#Physics-augmented_neural_networks
> [!LINK] 
>
>  [ScienceDirect Full Text PDF](file:///home/clement/snap/zotero-snap/common/Zotero/storage/JW58VFIV/Linden%20et%20al.%20-%202023%20-%20Neural%20networks%20meet%20hyperelasticity%20A%20guide%20to%20enforcing%20physics.pdf).

> [!Abstract]
>
> In the present work, a hyperelastic constitutive model based on neural networks is proposed which fulfills all common constitutive conditions by construction, and in particular, is applicable to compressible material behavior. Using different sets of invariants as inputs, a hyperelastic potential is formulated as a convex neural network, thus fulfilling symmetry of the stress tensor, objectivity, material symmetry, polyconvexity, and thermodynamic consistency. In addition, a physically sensible stress behavior of the model is ensured by using analytical growth terms, as well as normalization terms which ensure the undeformed state to be stress free and with zero energy. In particular, polyconvex, invariant-based stress normalization terms are formulated for both isotropic and transversely isotropic material behavior. By fulfilling all of these conditions in an exact way, the proposed physics-augmented model combines a sound mechanical basis with the extraordinary flexibility that neural networks offer. Thus, it harmonizes the theory of hyperelasticity developed in the last decades with the up-to-date techniques of machine learning. Furthermore, the non-negativity of the hyperelastic neural network-based potentials is numerically examined by sampling the space of admissible deformations states, which, to the best of the authors’ knowledge, is the only possibility for the considered nonlinear compressible models. For the isotropic neural network model, the sampling space required for that is reduced by analytical considerations. In addition, a proof for the non-negativity of the compressible Neo-Hooke potential is presented. The applicability of the model is demonstrated by calibrating it on data generated with analytical potentials, which is followed by an application of the model to finite element simulations. In addition, an adaption of the model to noisy data is shown and its extrapolation capability is compared to models with reduced physical background. Within all numerical examples, excellent and physically meaningful predictions have been achieved with the proposed physics-augmented neural network.
>.
> 
# Notes

- Should use their framework if using hyperelasticity

# Guidelines

- Objective strain measures easily violate polyconvexity conditions (but [@thakolkaranNNEUCLIDDeeplearningHyperelasticity2022] say it's fine to not enforce polyconvexity, as a neural network convex on an objective measure is locally convex wrt F so stable while able to predict non-uniqueness in solutions. Yet [@thakolkaranCanKANCANs2025] from the same authors say they use (new) fully polyconvex invariants)
- Normalization conditions (P(F=I) = 0, W(F=I) = 0) used in [@thakolkaranNNEUCLIDDeeplearningHyperelasticity2022] are apparently not polyconvex. But the ones used in [@thakolkaranCanKANCANs2025] are ? maybe
- Growth conditions are important : $\psi \rightarrow \infty$ as $J \rightarrow 0^+$ and $J \rightarrow \infty$ . They use an additional term $\psi^{growth} = \left( J + \frac{1}{J} -2 \right)^2$ 
- some material symmetries make polyconvex energy impossible
- formulating the hyperelastic potential in terms of invariants of the right Cauchy–Green tensor implies symmetry of the Cauchy stress tensor σ, which ensures the conservation of angular momentum
- If using J as an additional invariant (argument of polyconvexity), the activation functions of the first layer only have to be convex wrt J, not nondecreasing ==> Using also a negative J (like -2J) 
- + tons of small tips in the annex
