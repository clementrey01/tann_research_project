---
Title: "Data-driven material modeling based on the Constitutive Relation Error"
Year: '2024'
Journal: "Advanced Modeling and Simulation in Engineering Sciences"
Authors: " Ladevèze Pierre , Chamoin Ludovic ,"
---
> [!Cite]
> 1. Ladevèze, P. & Chamoin, L. Data-driven material modeling based on the Constitutive Relation Error. _Adv. Model. and Simul. in Eng. Sci._ **11**, 23 (2024).

>[!Synth]
>**Contribution**:: 
>
>**Related**:: [@benadyPhysicsaugmentedNeuralNetworks] [@nguyenMCREbasedParameterIdentification2022]
>

>[!md]
> **FirstAuthor**:: Ladevèze, Pierre  
> **Author**:: Chamoin, Ludovic  
~    
> **Title**:: Data-driven material modeling based on the Constitutive Relation Error  
> **Year**:: 2024   
> **Citekey**:: ladevezeDatadrivenMaterialModeling2024  
> **itemType**:: journalArticle  
> **Journal**:: *Advanced Modeling and Simulation in Engineering Sciences*  
> **Volume**:: 11  
> **Issue**:: 1   
> **Pages**:: 23  
> **DOI**:: 10.1186/s40323-024-00279-x    

### Tags

#Constitutive_Relation_Error 
#Data-driven_modeling 
#Elasto-(visco-)plasticity 
#Materials_science
> [!LINK] 
>
>  [Full Text PDF](file:///home/clement/snap/zotero-snap/common/Zotero/storage/VVN2QLZ2/Ladevèze%20et%20Chamoin%20-%202024%20-%20Data-driven%20material%20modeling%20based%20on%20the%20Constitutive%20Relation%20Error.pdf).

> [!Abstract]
>
> Prior to any numerical development, the paper objective is to answer first to a fundamental question: what is the mathematical form of the most general data-driven constitutive model for stable materials, taking maximum account of knowledge from physics and materials science? Here we restrict ourselves to elasto-(visco-)plastic materials under the small displacement assumption. The experimental data consists of full-field measurements from a family of tested mechanical structures. In this framework, a general data-driven approach is proposed to learn the constitutive model (in terms of thermodynamic potentials) from data. A key element that defines the proposed data-driven approach is a tool: the Constitutive Relation Error (CRE); the data-driven model is then the minimizer of the CRE. A notable aspect of this procedure is that it leads to quasi-explicit formulations of the optimal constitutive model. Eventually, a modified Constitutive Relation Error is introduced to take measurement noise into account.
>.
> 
# Notes

**Internal state variables** : as shown by [@flaschelConvexNeuralNetworks2025], a transformation of ISV can lead to the same behaviour. They introduce the Normal formulation of the ISV.

Use the framework of the Standard Materials (Nguyen 1975) describing the whole model by one function

Use convex optimization

Simonetto 2020 : convex $\psi$ as convex envelope of quasi-affine convex functions

CRE : exact solution in linear elasticity

**ISVs** : introduce (also) $\varepsilon^p = \varepsilon - \mathbf{K}^{-1} \sigma$ 

**Decoupling hypothesis** : $$\psi = \frac{1}{2} Tr [\mathbf{K} \varepsilon_e \varepsilon_e] + \varphi(\mathbf{X}, p)$$
With p the cumulated inelastic strain (ig could be part of the ISV too)

**Normal formulation** : since ISV couples $\mathbf{(X, Y)}$ are not unique, choose $\mathbf{(\tilde{X}, \tilde{Y})}$ so that : 
$$\mathbf{\tilde{X}} = \mathbf{\Lambda \tilde{Y}}$$
with $\mathbf{\Lambda}$ a constant linear symmetric operator, often $\mathbf{\Lambda = I}$ 

Allows to write : 
$$\psi = \frac{1}{2} Tr [\mathbf{K} \varepsilon_e \varepsilon_e] + \frac{1}{2} \mathbf{\tilde{X}} \cdot \mathbf{\tilde{X}} + \frac{1}{2} \tilde{p}^2$$
while preserving dissipation

