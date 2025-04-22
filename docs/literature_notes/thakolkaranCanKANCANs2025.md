---
Title: "Can KAN CANs? Input-convex Kolmogorov-Arnold Networks (KANs) as hyperelastic constitutive artificial neural networks (CANs)"
Year: '2025'
Journal: ""
Authors: " Thakolkaran Prakash , Guo Yaqi , Saini Shivam , Peirlinck Mathias , Alheit Benjamin , Kumar Siddhant ,"
---
> [!Cite]
> 1. Thakolkaran, P. _et al._ Can KAN CANs? Input-convex Kolmogorov-Arnold Networks (KANs) as hyperelastic constitutive artificial neural networks (CANs). Preprint at [https://doi.org/10.48550/arXiv.2503.05617](https://doi.org/10.48550/arXiv.2503.05617) (2025).

>[!Synth]
>**Contribution**:: Use Input-convex KANs to do unsupervised CL learning of DIC experiment with FEM
>
>**Related**:: [@flaschelConvexNeuralNetworks2025] 
>

>[!md]
> **FirstAuthor**:: Thakolkaran, Prakash  
> **Author**:: Guo, Yaqi  
> **Author**:: Saini, Shivam  
> **Author**:: Peirlinck, Mathias  
> **Author**:: Alheit, Benjamin  
> **Author**:: Kumar, Siddhant  
~    
> **Title**:: Can KAN CANs? Input-convex Kolmogorov-Arnold Networks (KANs) as hyperelastic constitutive artificial neural networks (CANs)  
> **Year**:: 2025   
> **Citekey**:: thakolkaranCanKANCANs2025  
> **itemType**:: preprint  
> **DOI**:: 10.48550/arXiv.2503.05617    

### Tags

#Computer_Science_-_Machine_Learning
> [!LINK] 
>
>  [Preprint PDF](file:///home/clement/snap/zotero-snap/common/Zotero/storage/64DN29GN/Thakolkaran%20et%20al.%20-%202025%20-%20Can%20KAN%20CANs%20Input-convex%20Kolmogorov-Arnold%20Networks%20(KANs)%20as%20hyperelastic%20constitutive%20artificial.pdf).

> [!Abstract]
>
> Traditional constitutive models rely on hand-crafted parametric forms with limited expressivity and generalizability, while neural network-based models can capture complex material behavior but often lack interpretability. To balance these trade-offs, we present Input-Convex Kolmogorov-Arnold Networks (ICKANs) for learning polyconvex hyperelastic constitutive laws. ICKANs leverage the Kolmogorov-Arnold representation, decomposing the model into compositions of trainable univariate spline-based activation functions for rich expressivity. We introduce trainable input-convex splines within the KAN architecture, ensuring physically admissible polyconvex hyperelastic models. The resulting models are both compact and interpretable, enabling explicit extraction of analytical constitutive relationships through an input-convex symbolic regression techinque. Through unsupervised training on full-field strain data and limited global force measurements, ICKANs accurately capture nonlinear stress-strain behavior across diverse strain states. Finite element simulations of unseen geometries with trained ICKAN hyperelastic constitutive models confirm the framework's robustness and generalization capability.
>.
> 
# Notes

- Use special KAN setting, to be read carefully
- Use the equilibrium gap method of EUCLID
- Use kernel ridge regression
