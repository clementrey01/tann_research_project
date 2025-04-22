---
Title: "A POD-TANN Approach for the Multiscale Modeling of Materials and Macro-Element Derivation in Geomechanics"
Year: '2025'
Journal: "International Journal for Numerical and Analytical Methods in Geomechanics"
Authors: " Piunno Giovanni , Stefanou Ioannis , Jommi Cristina ,"
---
> [!Cite]
> 1. Piunno, G., Stefanou, I. & Jommi, C. A POD-TANN Approach for the Multiscale Modeling of Materials and Macro-Element Derivation in Geomechanics. _International Journal for Numerical and Analytical Methods in Geomechanics_ **49**, 700–719 (2025).

>[!Synth]
>**Contribution**:: Replaces the AE for ISV detection by a POD - faster and more reliable
>
>**Related**:: [@masiThermodynamicsbasedArtificialNeural2021a] and all TAN
>

>[!md]
> **FirstAuthor**:: Piunno, Giovanni  
> **Author**:: Stefanou, Ioannis  
> **Author**:: Jommi, Cristina  
~    
> **Title**:: A POD-TANN Approach for the Multiscale Modeling of Materials and Macro-Element Derivation in Geomechanics  
> **Year**:: 2025   
> **Citekey**:: piunnoPODTANNApproachMultiscale2025  
> **itemType**:: journalArticle  
> **Journal**:: *International Journal for Numerical and Analytical Methods in Geomechanics*  
> **Volume**:: 49  
> **Issue**:: 2   
> **Pages**:: 700-719  
> **DOI**:: 10.1002/nag.3891    

### Tags

#geomechanics 
#macro-element 
#multiscale 
#POD 
#ROM 
#TANN
> [!LINK] 
>
>  [Version soumise](file:///home/clement/snap/zotero-snap/common/Zotero/storage/6F8GLSDR/Piunno%20et%20al.%20-%202025%20-%20A%20POD-TANN%20Approach%20for%20the%20Multiscale%20Modeling%20of%20Materials%20and%20Macro-Element%20Derivation%20in%20Geomech.pdf).

> [!Abstract]
>
> This paper introduces a novel approach that combines proper orthogonal decomposition (POD) with thermodynamics-based artificial neural networks (TANNs) to capture the macroscopic behavior of complex inelastic systems and derive macro-elements in geomechanics. The methodology leverages POD to extract macroscopic internal state variables from microscopic state information, thereby enriching the macroscopic state description used to train an energy potential network within the TANN framework. The thermodynamic consistency provided by TANN, combined with the hierarchical nature of POD, allows to reproduce complex, nonlinear inelastic material behaviors, as well as macroscopic geomechanical systems responses. The approach is validated through applications of increasing complexity, demonstrating its capability to reproduce high-fidelity simulation data. The applications proposed include the homogenization of continuous inelastic representative unit cells and the derivation of a macro-element for a geotechnical system involving a monopile in a clay layer subjected to horizontal loading. Eventually, the projection operators directly obtained via POD are exploited to easily reconstruct the microscopic fields. The results indicate that the POD-TANN approach not only offers accuracy in reproducing the studied constitutive responses, but also reduces computational costs, making it a practical tool for the multiscale modeling of heterogeneous inelastic geomechanical systems.
>.
> 
# Notes

The POD modes are decomposed like this : 
$$
S \sim \hat{S} = \Phi Z 
$$
with $\Phi$ n time-invariant, spatially varying fields, and $Z$ the ISV matrix, space-independent, whose columns represent the coefficients of $\Phi$ at each snapshot.

The knowledge of $Z$ by POD allows also to know $\dot{Z}$ , not needing a dissipation NN.

A representative unit cell is modeled. At the entry of the model are the macroscopic strain, the ISV and their time derivative. 

The model has one layer.

It uses supervised training : the internal coordinates are 
$$
\chi = [\varepsilon_i^{el}, \varepsilon_i^{pl}, J_{2,max}^{pl}]
$$
Which make in total 13 coordinates and represent the complete state of the system at any time.

They use free energy as the reconstruction error :
$$
err_{\psi}(t) = \frac{\psi(t) - \bar{\psi}(t)}{\psi_{mean}}
$$
The dataset is built with random increments.


## Remarks
- Non objectivity of the representation
- Technically, a bit of negative dissipation at some points