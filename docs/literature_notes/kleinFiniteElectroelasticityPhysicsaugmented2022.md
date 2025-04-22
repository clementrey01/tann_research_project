---
Title: "Finite electro-elasticity with physics-augmented neural networks"
Year: '2022'
Journal: "Computer Methods in Applied Mechanics and Engineering"
Authors: " Klein Dominik K. , Ortigosa Rogelio , Martínez-Frutos Jesús , Weeger Oliver ,"
---
> [!Cite]
> 1. Klein, D. K., Ortigosa, R., Martínez-Frutos, J. & Weeger, O. Finite electro-elasticity with physics-augmented neural networks. _Computer Methods in Applied Mechanics and Engineering_ **400**, 115501 (2022).

>[!Synth]
>**Contribution**:: Some physics make polyconvexity impossible. Also, interesting about data adimensionalization
>
>**Related**:: [@kleinPolyconvexAnisotropicHyperelasticity2022] [@lindenNeuralNetworksMeet2023] 
>

>[!md]
> **FirstAuthor**:: Klein, Dominik K.  
> **Author**:: Ortigosa, Rogelio  
> **Author**:: Martínez-Frutos, Jesús  
> **Author**:: Weeger, Oliver  
~    
> **Title**:: Finite electro-elasticity with physics-augmented neural networks  
> **Year**:: 2022   
> **Citekey**:: kleinFiniteElectroelasticityPhysicsaugmented2022  
> **itemType**:: journalArticle  
> **Journal**:: *Computer Methods in Applied Mechanics and Engineering*  
> **Volume**:: 400   
> **Pages**:: 115501  
> **DOI**:: 10.1016/j.cma.2022.115501    

### Tags

#Computer_Science_-_Computational_Engineering,_Finance,_and_Science
> [!LINK] 
>
>  [PDF](file:///home/clement/snap/zotero-snap/common/Zotero/storage/WBQH7P3B/Klein%20et%20al.%20-%202022%20-%20Finite%20electro-elasticity%20with%20physics-augmented%20neural%20networks.pdf).

> [!Abstract]
>
> In the present work, a machine learning based constitutive model for electro-mechanically coupled material behavior at ﬁnite deformations is proposed. Using diﬀerent sets of invariants as inputs, an internal energy density is formulated as a convex neural network. In this way, the model fulﬁlls the polyconvexity condition which ensures material stability, as well as thermodynamic consistency, objectivity, material symmetry, and growth conditions. Depending on the considered invariants, this physics-augmented machine learning model can either be applied for compressible or nearly incompressible material behavior, as well as for arbitrary material symmetry classes. The applicability and versatility of the approach is demonstrated by calibrating it on transversely isotropic data generated with an analytical potential, as well as for the eﬀective constitutive modeling of an analytically homogenized, transversely isotropic rank-one laminate composite and a numerically homogenized cubic metamaterial. These examinations show the excellent generalization properties that physics-augmented neural networks oﬀer also for multi-physical material modeling such as nonlinear electro-elasticity.
>.
> 
# Notes

- Some energies (like in multiphysics) polyconvexity impossible
- May be important to adimensionalize thedata to remove scale issues between data, especially when computing derivatives (would normalization work ?)
