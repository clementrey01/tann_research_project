---
Title: "Prediction of local elasto-plastic stress and strain fields in a two-phase composite microstructure using a deep convolutional neural network"
Year: '2024'
Journal: "Computer Methods in Applied Mechanics and Engineering"
Authors: " Saha Indrashish , Gupta Ashwini , Graham-Brady Lori ,"
---
> [!Cite]
> 1. Saha, I., Gupta, A. & Graham-Brady, L. Prediction of local elasto-plastic stress and strain fields in a two-phase composite microstructure using a deep convolutional neural network. _Computer Methods in Applied Mechanics and Engineering_ **421**, 116816 (2024).

>[!Synth]
>**Contribution**:: Uses CNNs to predict the elastoplastic stress-strain evolution of simple 2D geometry under a prescribed load path of compression/shear
>
>**Related**:: 
>

>[!md]
> **FirstAuthor**:: Saha, Indrashish  
> **Author**:: Gupta, Ashwini  
> **Author**:: Graham-Brady, Lori  
~    
> **Title**:: Prediction of local elasto-plastic stress and strain fields in a two-phase composite microstructure using a deep convolutional neural network  
> **Year**:: 2024   
> **Citekey**:: sahaPredictionLocalElastoplastic2024  
> **itemType**:: journalArticle  
> **Journal**:: *Computer Methods in Applied Mechanics and Engineering*  
> **Volume**:: 421   
> **Pages**:: 116816  
> **DOI**:: 10.1016/j.cma.2024.116816    

### Tags

#Composite_material 
#Deep_learning 
#Machine_learning 
#Plasticity 
#Strain_prediction 
#Stress_prediction
> [!LINK] 
>
>  [Version soumise](file:///home/clement/snap/zotero-snap/common/Zotero/storage/UWQ54E8Y/Saha%20et%20al.%20-%202024%20-%20Prediction%20of%20local%20elasto-plastic%20stress%20and%20strain%20fields%20in%20a%20two-phase%20composite%20microstructure.pdf).

> [!Abstract]
>
> Design and analysis of inelastic materials requires prediction of physical responses that evolve under loading. Numerical simulation of such behavior using finite element (FE) approaches can call for significant time and computational effort. To address this challenge, this paper demonstrates a deep learning (DL) framework that is capable of predicting micro-scale elasto-plastic strains and stresses in a two-phase medium, at a much greater speed than traditional FE simulations. The proposed framework uses a deep convolutional neural network (CNN), specifically a U-Net architecture with 3D operations, to map the composite microstructure to the corresponding stress and strain fields under a predetermined load path. In particular, the model is applied to a two-phase fiber reinforced plastic (FRP) composite microstructure subjected to a given loading-unloading path, predicting the corresponding stress and strain fields at discrete intermediate load steps. A novel two-step training approach provides more accurate predictions of stress, by first training the model to predict strain fields and then using those strain fields as input to the model that predicts the stress fields. This efficient data-driven approach enables accurate prediction of physical fields in inelastic materials, based solely on microstructure images and loading information.
>.
> 
# Notes

- Uses deep 3D CNNs (U-Nets) to describe the stress-strain local evolution of 2D geometries with circular fiber inclusions, using a predescribed compression/shear path
- time increments are represented as the 3rd dimension of the CNNs
- Uses FE models to train the neural network
- Provides insights in the architecture of the CNNs
- Very good agreement of overall strain-stress paths, tho unloading is a bit rough
- Smoothes the stress-strain gradients around the fibers

# Guidelines

- Batch normalization => Faster convergence
- Much better prediction if the stress-strain color maps from FEM at each time step are added in training
- Better stress prediction if the U-Net strain prediction is used to train the stress Unet (two steps)
- Better local predictions if the fields of matrix and fibers are separated before training (and combined later)

# Remarks

- Isn't really physics-infused yet predicts quite well
- Why not using stress-strain gradients from FEM in the loss function ? Couldn't it prevent smoothing ?
- Could we use the microstructure description from GANs to learn the relationship between the GAN descriptors and the stress-strain models ?
