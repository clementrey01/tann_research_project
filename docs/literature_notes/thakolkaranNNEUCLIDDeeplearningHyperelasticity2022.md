---
Title: "NN-EUCLID: Deep-learning hyperelasticity without stress data"
Year: '2022'
Journal: "Journal of the Mechanics and Physics of Solids"
Authors: " Thakolkaran Prakash , Joshi Akshay , Zheng Yiwen , Flaschel Moritz , De Lorenzis Laura , Kumar Siddhant ,"
---
> [!Cite]
> 1. Thakolkaran, P. _et al._ NN-EUCLID: Deep-learning hyperelasticity without stress data. _Journal of the Mechanics and Physics of Solids_ **169**, 105076 (2022).

>[!Synth]
>**Contribution**:: Define NN-Euclid for hyperelasticity
>
>**Related**:: [@thakolkaranCanKANCANs2025], [@flaschelConvexNeuralNetworks2025], [@lindenNeuralNetworksMeet2023], [@flaschelAutomatedDiscoveryGeneralized2023], [@benadyPhysicsaugmentedNeuralNetworks]
>

>[!md]
> **FirstAuthor**:: Thakolkaran, Prakash  
> **Author**:: Joshi, Akshay  
> **Author**:: Zheng, Yiwen  
> **Author**:: Flaschel, Moritz  
> **Author**:: De Lorenzis, Laura  
> **Author**:: Kumar, Siddhant  
~    
> **Title**:: NN-EUCLID: Deep-learning hyperelasticity without stress data  
> **Year**:: 2022   
> **Citekey**:: thakolkaranNNEUCLIDDeeplearningHyperelasticity2022  
> **itemType**:: journalArticle  
> **Journal**:: *Journal of the Mechanics and Physics of Solids*  
> **Volume**:: 169   
> **Pages**:: 105076  
> **DOI**:: 10.1016/j.jmps.2022.105076    

### Tags

#Constitutive_modeling 
#Convexity 
#Hyperelasticity 
#Neural_network 
#Unsupervised_learning
> [!LINK] 
>
>  [Texte intégral](file:///home/clement/snap/zotero-snap/common/Zotero/storage/6YH5AMH7/Thakolkaran%20et%20al.%20-%202022%20-%20NN-EUCLID%20Deep-learning%20hyperelasticity%20without%20stress%20data.pdf).

> [!Abstract]
>
> We propose a new approach for unsupervised learning of hyperelastic constitutive laws with physics-consistent deep neural networks. In contrast to supervised learning, which assumes the availability of stress–strain pairs, the approach only uses realistically measurable full-field displacement and global reaction force data, thus it lies within the scope of our recent framework for Efficient Unsupervised Constitutive Law Identification and Discovery (EUCLID) and we denote it as NN-EUCLID. The absence of stress labels is compensated for by leveraging a physics-motivated loss function based on the conservation of linear momentum to guide the learning process. The constitutive model is based on input-convex neural networks, which are capable of learning a function that is convex with respect to its inputs. By employing a specially designed neural network architecture, multiple physical and thermodynamic constraints for hyperelastic constitutive laws, such as material frame indifference, material stability, and stress-free reference configuration are automatically satisfied. We demonstrate the ability of the approach to accurately learn several hidden isotropic and anisotropic hyperelastic constitutive laws – including e.g., Mooney–Rivlin, Arruda–Boyce, Ogden, and Holzapfel models – without using stress data. For anisotropic hyperelasticity, the unknown anisotropic fiber directions are automatically discovered jointly with the constitutive model. The neural network-based constitutive models show good generalization capability beyond the strain states observed during training and are readily deployable in a general finite element framework for simulating complex mechanical boundary value problems with good accuracy.
>.
> 
# Notes

$W(F)$ : not objective
$W(E(F))$ : objective.
Problem : E is not convex in F. BUT it is Locally convex in F, which ensures local stability but can make W not convex in F ==> good for bucking and other phenomena.
See [@thakolkaranCanKANCANs2025] to define invariants polyconvex in F
