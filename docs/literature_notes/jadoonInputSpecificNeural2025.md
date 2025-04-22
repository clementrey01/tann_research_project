---
Title: "Input Specific Neural Networks"
Year: '2025'
Journal: ""
Authors: " Jadoon Asghar A. , Seidl D. Thomas , Jones Reese E. , Fuhg Jan N. ,"
---
> [!Cite]
> 1. Jadoon, A. A., Seidl, D. T., Jones, R. E. & Fuhg, J. N. Input Specific Neural Networks. Preprint at [https://doi.org/10.48550/arXiv.2503.00268](https://doi.org/10.48550/arXiv.2503.00268) (2025).

>[!Synth]
>**Contribution**:: Introduces input-specific neural networks, which can have different constraints on different inputs
>
>**Related**:: 
>

>[!md]
> **FirstAuthor**:: Jadoon, Asghar A.  
> **Author**:: Seidl, D. Thomas  
> **Author**:: Jones, Reese E.  
> **Author**:: Fuhg, Jan N.  
~    
> **Title**:: Input Specific Neural Networks  
> **Year**:: 2025   
> **Citekey**:: jadoonInputSpecificNeural2025  
> **itemType**:: preprint  
> **DOI**:: 10.48550/arXiv.2503.00268    

### Tags

#Computer_Science_-_Artificial_Intelligence 
#Computer_Science_-_Computational_Engineering,_Finance,_and_Science 
#Computer_Science_-_Machine_Learning 
#Computer_Science_-_Neural_and_Evolutionary_Computing
> [!LINK] 
>
>  [PDF](file:///home/clement/snap/zotero-snap/common/Zotero/storage/FAL94WV4/Jadoon%20et%20al.%20-%202025%20-%20Input%20Specific%20Neural%20Networks.pdf).

> [!Abstract]
>
> Neural networks have emerged as powerful tools for mapping between inputs and outputs. However, their black-box nature limits the ability to encode or impose specific structural relationships between inputs and outputs. While various studies have introduced architectures that ensure the network’s output adheres to a particular form in relation to certain inputs, the majority of these approaches impose constraints on only a single set of inputs, leaving others unconstrained. This paper introduces a novel neural network architecture, termed the Input Specific Neural Network (ISNN), which extends this concept by allowing scalar-valued outputs to be subject to multiple constraints. Specifically, the ISNN can enforce convexity in some inputs, non-decreasing monotonicity combined with convexity with respect to others, and simple non-decreasing monotonicity or arbitrary relationships with additional inputs. To the best of our knowledge, this is the first work that proposes a framework that simultaneously comprehensively imposes all these constraints. The paper presents two distinct ISNN architectures, along with equations for the first and second derivatives of the output with respect to the inputs. These networks are broadly applicable.
>.
> 
# Notes

Main interest : invariants.

Using for example the isotropic invariants $$(\mathcal{I}_1, \mathcal{I}_2, \mathcal{I}_3) = (tr(\mathbf{C}), tr(Cof \mathbf{C}), J=det\mathbf{F})$$
$\mathcal{I}_1$ and $\mathcal{I}_2$ are convex transformations of the inputs, thus the NN layer needs to be convex **and non-decreasing** (positive weights between layers)
But $\mathcal{I}_3$ is an argument of polycovexity, hence the NN layer only needs to be convex, so **the weights are arbitrary**. In ICNNs, this issue is solved by adding $\mathcal{I}_3^* = -2\mathcal{I}_3$ , thus adding an invariant. I does not restrain the ouput space but makes it more complicated to train.

ISNNs solve this issue by using different conditions on different inputs. Hence only $\mathcal{I}_3$ is needed.