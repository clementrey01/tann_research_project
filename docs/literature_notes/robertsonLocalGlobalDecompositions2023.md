---
Title: "Local–Global Decompositions for Conditional Microstructure Generation"
Year: '2023'
Journal: "Acta Materialia"
Authors: " Robertson Andreas E. , Kelly Conlain , Buzzy Michael , Kalidindi Surya R. ,"
---
> [!Cite]
> 1. Robertson, A. E., Kelly, C., Buzzy, M. & Kalidindi, S. R. Local–Global Decompositions for Conditional Microstructure Generation. _Acta Materialia_ **253**, 118966 (2023).

>[!Synth]
>**Contribution**:: Fixes global correlation problems of NNs with scarce data by developing local-global decomposition : using GRF to have global features and a Scored-based Denoising Deep Generative Model to learn the smaller-scaled features
>
>**Related**:: 
>

>[!md]
> **FirstAuthor**:: Robertson, Andreas E.  
> **Author**:: Kelly, Conlain  
> **Author**:: Buzzy, Michael  
> **Author**:: Kalidindi, Surya R.  
~    
> **Title**:: Local–Global Decompositions for Conditional Microstructure Generation  
> **Year**:: 2023   
> **Citekey**:: robertsonLocalGlobalDecompositions2023  
> **itemType**:: journalArticle  
> **Journal**:: *Acta Materialia*  
> **Volume**:: 253   
> **Pages**:: 118966  
> **DOI**:: 10.1016/j.actamat.2023.118966    

### Tags

#2-Point_statistics 
#Conditional_microstructure_generation 
#Data-efficient_training 
#Efficient_generation 
#Score_based_denoising_diffusion
> [!LINK] 
>
>  [ScienceDirect Full Text PDF](file:///home/clement/snap/zotero-snap/common/Zotero/storage/52TTAIC8/Robertson%20et%20al.%20-%202023%20-%20Local–Global%20Decompositions%20for%20Conditional%20Microstructure%20Generation.pdf).

> [!Abstract]
>
> Conditional microstructure generation tools offer an important, inexpensive pathway to constructing statistically diverse datasets for Integrated Computational Materials Engineering and Materials Informatics efforts. To provide this utility in practice, an ideal generative framework must be able to efficiently, systematically, and robustly generate microstructures corresponding to selected spatial statistics (e.g., 1- and 2-point statistics) while also producing realistic local features (e.g., shapes and sizes of individual phase constituents). Because of the austerity of these requirements, generative frameworks often target either statistical conditioning or visual realism, but not both. In this paper, we propose to bridge these two approaches by approximating a microstructure’s generating process (i.e., its stochastic microstructure function) using a two layer semi-directed probabilistic graphical model. The first layer – a Gaussian Random Field (GRF) – provides direct control of the 1- and 2-point statistics. The second layer – a Score Based Generative Deep Learning model – postprocesses GRF predictions to refine local features while preserving global patterning. To understand and evaluate our proposed framework, we apply it to generate statistically equivalent N-phase microstructures from experimental references, including a 2-Phase Nickel-based Super Alloy and a 3-phase α−β Titanium alloy. Through these two case studies, we demonstrate that our framework successfully matches both lower-order (1- and 2-point statistics) and several salient higher-order statistics. Additionally, we briefly explore the capacity of these models to extrapolate outside of their training data by varying the input 2-point statistics. We discuss the value of this ability towards systematically generating diverse microstructure datasets.
>.
> 
# Notes

- Uses 2D images, with N phases
- Can be directly conditioned using Bayes Rule
- Decomposes the image in two correlation lengths (feature lengths) :
	- Global spatial correlations (here 1- and 2-points correlation)
	- Local spatial correlations (not defined)
- The structure with global spatial correlations is generated with a classical GRF of one structure
- Then a Score-based denoising model is trained on small patches of the structure to learn the local correlations
- Allows to use only one image without losing global correlations by using GRF
- Allows to learn local correlations without using very complex local parameters
- Creates periodic systems, ideal for codes with periodic boundaries (FFT)

# Remarks

- The model has an influence on the 2-points statistics so disturbs the global correlation
- Still lacks a bit of sharpness of details
- Only 2D so far, and only considers statistical details

