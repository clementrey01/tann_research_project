---
Title: "Multiscale modeling of inelastic materials with Thermodynamics-based Artificial Neural Networks (TANN)"
Year: '2022'
Journal: "Computer Methods in Applied Mechanics and Engineering"
Authors: " Masi Filippo , Stefanou Ioannis ,"
---
> [!Cite]
> 1. Masi, F. & Stefanou, I. Multiscale modeling of inelastic materials with Thermodynamics-based Artificial Neural Networks (TANN). _Computer Methods in Applied Mechanics and Engineering_ **398**, 115190 (2022).

>[!Synth]
>**Contribution**:: Defines multiscale simulation with TANNs using asymptotic homogeneization
>
>**Related**:: [@masiThermodynamicsbasedArtificialNeural2021a] [@masiEvolutionTANNIdentification2023]
>

>[!md]
> **FirstAuthor**:: Masi, Filippo  
> **Author**:: Stefanou, Ioannis  
~    
> **Title**:: Multiscale modeling of inelastic materials with Thermodynamics-based Artificial Neural Networks (TANN)  
> **Year**:: 2022   
> **Citekey**:: masiMultiscaleModelingInelastic2022a  
> **itemType**:: journalArticle  
> **Journal**:: *Computer Methods in Applied Mechanics and Engineering*  
> **Volume**:: 398   
> **Pages**:: 115190  
> **DOI**:: 10.1016/j.cma.2022.115190    

### Tags

#Microstructure 
#Deep_learning 
#Constitutive_modeling 
#Homogenization 
#Multiscale_modeling 
#Thermodynamics
> [!LINK] 
>
>  [Version soumise](file:///home/clement/snap/zotero-snap/common/Zotero/storage/UU3GZ72L/Masi%20et%20Stefanou%20-%202022%20-%20Multiscale%20modeling%20of%20inelastic%20materials%20with%20Thermodynamics-based%20Artificial%20Neural%20Networks%20(TAN.pdf).

> [!Abstract]
>
> The mechanical behavior of inelastic materials with microstructure is very complex and hard to grasp with heuristic, empirical constitutive models. For this purpose, multiscale, homogenization approaches are often used for performing reliable, accurate predictions of the macroscopic mechanical behavior of solids and structures. Nevertheless, the calculation cost of such approaches is extremely high and prohibitive for real-scale applications involving inelastic materials. Recently, data-driven approaches based on machine learning and, in particular, deep learning have risen as a promising alternative to replace ad-hoc constitutive laws and speed-up multiscale numerical methods. However, such approaches require huge amounts of high quality data, fail to give reliable predictions outside the training range and they lack a rigorous frame based on the laws of physics and thermodynamics. As a result, their application to model materials with complex microstructure in inelasticity is not yet established. Here, we propose the so-called Thermodynamics-based Artificial Neural Networks (TANN) for the constitutive modeling of materials with inelastic and complex microstructure. Our approach integrates thermodynamics-aware dimensionality reduction techniques and thermodynamics-based deep neural networks to identify, in an autonomous way, the constitutive laws and discover the internal state variables of complex inelastic materials. The ability of TANN in delivering high-fidelity, physically consistent predictions is demonstrated through several examples both at the microscopic and macroscopic scale. The efficiency and accuracy of TANN in predicting the average and local stress–strain response, the free-energy and the dissipation rate is demonstrated for both regular and perturbed two- and three-dimensional lattice microstructures in inelasticity. TANN manage to identify the internal state variables that characterize the inelastic deformation of the complex microstructural fields. These internal state variables are then used to reconstruct the microdeformation fields of the microstructure at a given state. Finally, a double-scale homogenization scheme (FEM×TANN) is used to solve a large scale boundary value problem. The high performance of the homogenized model using TANN is illustrated through detailed comparisons with microstructural calculations at large scale. An excellent agreement is shown for a variety of monotonous and cyclic stress–strain paths.
>.
> 
# Notes

## Volume averaging under periodic conditions

- Periodic displacement fields and anti-periodic traction vectors 
- Lagrangian (material derivative) ==> Time derivative and volume averaging commute without the need of Reynolds transport vector (like in Eulerian description)
- **Important** : Hypothesis to read S = d $\Psi$ / dt (not mentioned in the article, thanks book of Habibou) : $\dot{\mathbf{F}}$, $\dot{\Theta}$ and $\dot{Z}$ are unrelated ==> no dissipative stress for example, since $\frac{d \Psi}{d\mathbf{F}} - \mathbf{P} = 0$ at all times
- ISVs and their rates do not appear in the balance equatoin of the internal energy + their dissipation must be nonnegative


## Data generation

SInce process history is not needed : 
- Assuming the same reference state (stress-free, displacement-free) at $t_0$ :
	- A random increment of displacement, following a standard distribution, is applied and the data is computed at $\Delta t$ 
	- All the data obtained at $\Delta t$ for the random increments are shuffled
	- Then a sequence of strain-stress data is obtained

## Multiscale analysis

First, the microscale problem is solved : isolate the RVE, train it over a wide range of parameters ==> Trained model

Then, perform the FEM / FFT analysis by simply replacing the constitutive law by the NN in recall mode
