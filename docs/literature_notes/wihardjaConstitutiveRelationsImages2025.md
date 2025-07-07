---
Title: "Constitutive relations from images"
Year: '2025'
Journal: ""
Authors: " Wihardja Adeline , Bhattacharya Kaushik ,"
---
> [!Cite]
> 1. Wihardja, A. & Bhattacharya, K. Constitutive relations from images. Preprint at [https://doi.org/10.48550/arXiv.2504.00898](https://doi.org/10.48550/arXiv.2504.00898) (2025).

>[!Synth]
>**Contribution**:: Develops integrated DIC inverse problem to find the constitutive relation directly from images
>
>**Related**:: 
>

>[!md]
> **FirstAuthor**:: Wihardja, Adeline  
> **Author**:: Bhattacharya, Kaushik  
~    
> **Title**:: Constitutive relations from images  
> **Year**:: 2025   
> **Citekey**:: wihardjaConstitutiveRelationsImages2025  
> **itemType**:: preprint  
> **DOI**:: 10.48550/arXiv.2504.00898    

### Tags

#Condensed_Matter_-_Materials_Science
> [!LINK] 
>
>  [PDF](file:///home/clement/snap/zotero-snap/common/Zotero/storage/TQKI7NXL/Wihardja%20et%20Bhattacharya%20-%202025%20-%20Constitutive%20relations%20from%20images.pdf).

> [!Abstract]
>
> Constitutive relations close the balance laws of continuum mechanics and serves as the surrogate for a material in the design and engineering process. The problem of obtaining the constitutive relations is an indirect inverse problem where both the relation and the quantities that define the relation have to be inferred from experimental observations. The advent of full-field observation techniques promises a new ability of learning constitutive relations in realistic operational conditions. However, this is done in two steps, first obtaining deformations from the images, and then obtaining the constitutive relation from deformations and forces. This leads to a variety of difficulties. In this paper, we propose a novel approach that enables us to obtain constitutive relation directly from the raw data consisting of images and force measurements.
>.
> 
# Notes

## Idea

**Using an integrated inverse problem to solve at the same time displacement and constitutive relations from images**

## Requirements and limits

- DIC-like images, so with identifiable patterns like speckles
- A known type of constitutive models (could maybe be further extended)
- So far, only finite elasticity (but already gud)

##### Why ?

- DIC has problems, namely it does not necessarily converge, especially with cracks, shear bands and other finite deformation issues, + it uses a set of base functions which do not necessarily match with the reality

##### Way it is solved

- The displacement is solved as an equilibrium problem, then the constitutive relation is derivated from an adjoint state problem of the free energy
