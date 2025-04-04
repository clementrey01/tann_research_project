---
Title: "A Review on Data-Driven Constitutive Laws for Solids"
Year: '2024'
Journal: "Archives of Computational Methods in Engineering"
Authors: " Fuhg Jan N. , Anantha Padmanabha Govinda , Bouklas Nikolaos , Bahmani Bahador , Sun WaiChing , Vlassis Nikolaos N. , Flaschel Moritz , Carrara Pietro , De Lorenzis Laura ,"
---
> [!Cite]
> 1. Fuhg, J. N. _et al._ A Review on Data-Driven Constitutive Laws for Solids. _Arch Computat Methods Eng_ (2024) doi:[10.1007/s11831-024-10196-2](https://doi.org/10.1007/s11831-024-10196-2).

>[!Synth]
>**Contribution**:: Gives an extensive list of methods to derive constitutive laws from data, and their drawbacks
>
>**Related**:: 
>

>[!md]
> **FirstAuthor**:: Fuhg, Jan N.  
> **Author**:: Anantha Padmanabha, Govinda  
> **Author**:: Bouklas, Nikolaos  
> **Author**:: Bahmani, Bahador  
> **Author**:: Sun, WaiChing  
> **Author**:: Vlassis, Nikolaos N.  
> **Author**:: Flaschel, Moritz  
> **Author**:: Carrara, Pietro  
> **Author**:: De Lorenzis, Laura  
~    
> **Title**:: A Review on Data-Driven Constitutive Laws for Solids  
> **Year**:: 2024   
> **Citekey**:: fuhgReviewDataDrivenConstitutive2024  
> **itemType**:: journalArticle  
> **Journal**:: *Archives of Computational Methods in Engineering*  
> **DOI**:: 10.1007/s11831-024-10196-2    

### Tags

> [!LINK] 
>
>  [PDF](file:///home/clement/snap/zotero-snap/common/Zotero/storage/BZGJB3RN/Fuhg%20et%20al.%20-%202024%20-%20A%20Review%20on%20Data-Driven%20Constitutive%20Laws%20for%20Solids.pdf).

> [!Abstract]
>
> This review article highlights state-of-the-art data-driven techniques to discover, encode, surrogate, or emulate constitutive laws that describe the path-independent and path-dependent response of solids. Our objective is to provide an organized taxonomy to a large spectrum of methodologies developed in the past decades and to discuss the benefits and drawbacks of the various techniques for interpreting and forecasting mechanics behavior across different scales. Distinguishing between machine-learning-based and model-free methods, we further categorize approaches based on their interpretability and on their learning process/type of required data, while discussing the key problems of generalization and trustworthiness. We attempt to provide a road map of how these can be reconciled in a data-availability-aware context. We also touch upon relevant aspects such as data sampling techniques, design of experiment, verification, and validation.
>.
> 
# Notes

3 main sets of equations : 
1. Basic conservation principles : generally well known (equilibrium)
2. Kinematics of motion : generally well known (compatibility equations)
3. Constitutive laws : Empirical

How to better find constitutive laws ? 

2 problems arise :
1. Traditional experiments : basic loadings, limited data knowledge (overall strain/stress)
2. DIC/DVC experiments : many data to be analyzed, but :
	1. Standard NNs need too much data
	2. They overfit

=> Physics-infused NNs : less needed data, more parsimonious network ==> less overfitting
=> Unsupervised learning : does not require to know stress-strain pairs (often stress is lacking)

# List of methods

## Machine Learning

#### Interpretable approaches

###### Symbolic regression

Combines known matematical functions to fit a symbolic model to data

Advantages

- Highly interpretable
- Constraints can be incorporated
- High extrapolation power
- Low number of trainable parameters (also disadvantage, only 'simple' functions)

Disadvantages

- No guarantee of convergence
- Very long training time
- High degree of user knowledge needed (space of mathematical functions)
- Struggle with complex functional dependencies (low number of trainable parameters)


###### Sparse regression

Discovers a symbolic model expression from a predefined catalog of candidate models. Recent research is trying to automatize the task towards self-generated libraries (The language of hyperelastic materials, De Lorenzis et al)

Advantages
- Highly interpretable
- Constraints can be incorporated
- High extrapolation power
- Computational efficiency
- Guaranteed convergence for convex objective functions

Disadvantages

- High degree of user knowledge needed (space of mathematical functions)
- No guarantee of convergence for non-convex objective functions


#### Non-Interpretable approaches

###### 

