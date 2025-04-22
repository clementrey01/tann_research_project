---
Title: "Evolution TANN and the identification of internal variables and evolution equations in solid mechanics"
Year: '2023'
Journal: "Journal of the Mechanics and Physics of Solids"
Authors: " Masi Filippo , Stefanou Ioannis ,"
---
> [!Cite]
> 1. Masi, F. & Stefanou, I. Evolution TANN and the identification of internal variables and evolution equations in solid mechanics. _Journal of the Mechanics and Physics of Solids_ **174**, 105245 (2023).

>[!Synth]
>**Contribution**:: Learn the evolution law of internal variables to generalize potential at all length scales, and introduces network to learn internal variables from internal coordinates
>
>**Related**:: [@masiThermodynamicsbasedArtificialNeural2021a] [@fuhgReviewDataDrivenConstitutive2024] [@flaschelConvexNeuralNetworks2025] [@masiMultiscaleModelingInelastic2022a] [@flaschelAutomatedDiscoveryGeneralized2023] 
>

>[!md]
> **FirstAuthor**:: Masi, Filippo  
> **Author**:: Stefanou, Ioannis  
~    
> **Title**:: Evolution TANN and the identification of internal variables and evolution equations in solid mechanics  
> **Year**:: 2023   
> **Citekey**:: masiEvolutionTANNIdentification2023  
> **itemType**:: journalArticle  
> **Journal**:: *Journal of the Mechanics and Physics of Solids*  
> **Volume**:: 174   
> **Pages**:: 105245  
> **DOI**:: 10.1016/j.jmps.2023.105245    

### Tags

> [!LINK] 
>
>  [Version soumise](file:///home/clement/snap/zotero-snap/common/Zotero/storage/ZJPHKNBD/Masi%20et%20Stefanou%20-%202023%20-%20Evolution%20TANN%20and%20the%20identification%20of%20internal%20variables%20and%20evolution%20equations%20in%20solid%20mechani.pdf).

> [!Abstract]
>
> Data-driven and deep learning approaches have demonstrated to have the potential of replacing classical constitutive models for complex materials, displaying path-dependency and possessing multiple inherent scales. Yet, the necessity of structuring constitutive models with an incremental formulation has given rise to data-driven approaches where physical quantities, e.g. deformation, blend with artificial, non-physical ones, such as the increments in deformation and time. Neural networks and the consequent constitutive models depend, thus, on the particular incremental formulation, fail in identifying material representations locally in time, and suffer from poor generalization.
   Herein, we propose a new approach which allows, for the first time, to decouple the material representation from the incremental formulation. Inspired by the Thermodynamics-based Artificial Neural Networks (TANN) and the theory of the internal variables, the evolution TANN (eTANN) are continuous-time and, therefore, independent of the aforementioned artificial quantities. Key feature of the proposed approach is the identification of the evolution equations of the internal variables in the form of ordinary differential equations, rather than in an incremental discrete-time form.
   In this work, we focus attention to juxtapose and show how the various general notions of solid mechanics are implemented in eTANN. The laws of thermodynamics are hardwired in the structure of the network and allow predictions which are always consistent, independently of the range of the training dataset.
   Inspired by previous works, we propose a methodology that allows to identify, from data and first principles, admissible sets of internal variables from the microscopic fields in complex materials.
   The capabilities as well as the scalability of the proposed approach are demonstrated through several applications involving a broad spectrum of complex material behaviors, from plasticity to damage and viscosity (and combination of them). Finally, we show that the proposed approach can be used to speed-up state-of-the-art multiscale analyses, by virtue of asymptotic homogenization. eTANN provide excellent results compared to detailed fine-scale simulations and offer the possibility not only to describe the average macroscopic material behavior, but also micromechanical, complex mechanisms.

# Notes

- Introduces Neural network to learn the evolution law of internal variables : 
$$\frac{dz}{dt} = f(z, \varepsilon, \theta)$$ 
- Allows for learning dissipation laws of all kinds of materials, even without a dissipation potential (see Generalized standard materials,  [@flaschelAutomatedDiscoveryGeneralized2023] and [@flaschelConvexNeuralNetworks2025] )
- Uses GELU ==> 2 times differentiable activation function
- No need to know internal coordinates, automatically found by internal coordinates
- Promotes sparsity of internal variables by $\ell_1$ regularization in VAE and in $\psi$ network input of internal variables
- Uses pseudo $\ell_1-\ell_2$ norm : $$\||x|| = \left \{ \begin{array}{ll} |x| - \frac{\delta}{2} \; if \; |x| > \delta \\ \frac{x^2}{2\delta} \; else\end{array} \right . $$

##### Limitations
- More computationally expensive (another NN), requires some data
- Convexity of dissipation not ensured ==> can be unstable or not thermodynamically consistent well outside the traning range (see [@flaschelConvexNeuralNetworks2025] for inspiration)
- Cannot capture well non-smooth behaviours like rate independent plasticity
- Not really interpretable, especially internal coordinates

