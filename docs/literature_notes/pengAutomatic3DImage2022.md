---
Title: "Automatic 3D image based finite element modelling for metallic foams and accuracy verification of digital volume correlation"
Year: '2022'
Journal: "International Journal of Mechanical Sciences"
Authors: " Peng Chang , Liu Chang , Liao Zhenhao , Yang Bao , Tang Liqun , Yang Lei , Jiang Zhenyu ,"
---
> [!Cite]
> 1. Peng, C. _et al._ Automatic 3D image based finite element modelling for metallic foams and accuracy verification of digital volume correlation. _International Journal of Mechanical Sciences_ **235**, 107715 (2022).

>[!Synth]
>**Contribution**:: Amazing filtering of DVC, + ocnstruction of FE model based on DVC and supervised comparison
>
>**Related**:: 
>

>[!md]
> **FirstAuthor**:: Peng, Chang  
> **Author**:: Liu, Chang  
> **Author**:: Liao, Zhenhao  
> **Author**:: Yang, Bao  
> **Author**:: Tang, Liqun  
> **Author**:: Yang, Lei  
> **Author**:: Jiang, Zhenyu  
~    
> **Title**:: Automatic 3D image based finite element modelling for metallic foams and accuracy verification of digital volume correlation  
> **Year**:: 2022   
> **Citekey**:: pengAutomatic3DImage2022  
> **itemType**:: journalArticle  
> **Journal**:: *International Journal of Mechanical Sciences*  
> **Volume**:: 235   
> **Pages**:: 107715  
> **DOI**:: 10.1016/j.ijmecsci.2022.107715    

### Tags

#3D_image-based_modelling 
#Digital_volume_correlation 
#Finite_element_modelling 
#Image_processing 
#Metallic_foam
> [!LINK] 
>.

> [!Abstract]
>
> 3D image-based finite element (FE) modelling provides the feasibility to explore how the subtle structural features inside metallic foams affect their complex deformation and mechanical responses. But the modelling currently includes frequent manual modifications, which makes it a time and labor consuming task. The quality of generated model depends heavily on experienced creator. This paper demonstrates an automatic procedure to extract structure information from 3D images and generate reliable geometric models for meshing. With self-adaptive algorithms that fit local features of grayscale distribution and internal structure, high-fidelity FE models can be established efficiently without interference from subjective judgments. The generated FE models well reproduce the stress-strain relation and inhomogeneous deformation of aluminium foams, compared with experimental results. Using the simulation with a high-fidelity FE model as “ground truth”, the accuracy of digital volume correlation (DVC) in the deformation measurement of complex cellular materials is for the first time evaluated quantitatively and precisely, based on the definition of an equivalent displacement vector bridging the results obtained by FE simulation and by DVC.
>.
> 
# Notes

Read the part about filtering, K-Means, Sauvola etc, very very interesting

**Important** : from the cleaned DVC segmented data, they mesh the data. Then perform simulation.
IMPOSSIBLE to directly compare displacements. So they use subvolumes of 51³ voxels, centered at a POI, and use coordinates transformation of the FE nodes to find the value of the approximated voxel displacement, and compare the values of displacement.
