# Integrating Kolmogorov-Arnold Networks into Thermodynamically-Aware Neural Networks for Advanced Thermodynamic Modeling

## 1. Introduction: Bridging Thermodynamic Modeling and Advanced Neural Networks

Traditional approaches to thermodynamic modeling often encounter significant limitations when dealing with complex materials and processes. Methods like Finite Element Methods (FEM) can provide accurate results but are associated with substantial computational costs and time, especially for large-scale simulations.1 Furthermore, the development of accurate constitutive models for materials with intricate microstructures or those exhibiting non-linear behavior poses a considerable challenge for heuristic or empirical methods.2 These conventional techniques may also struggle to effectively capture phenomena occurring across multiple length scales and the temporal evolution of material properties with sufficient precision.

In response to these challenges, Thermodynamically-Aware Neural Networks (TANNs) have emerged as a promising paradigm for material modeling. TANNs leverage the power of artificial neural networks to learn the constitutive equations of complex materials by directly incorporating the fundamental laws of thermodynamics into their architecture.4 By embedding these physical principles, TANNs can generate thermodynamically consistent predictions, even for data outside the training range.5 Moreover, these networks offer the potential for significantly faster computations compared to traditional numerical methods, making them attractive for large-scale simulations and real-time applications.1

A recent advancement in the field of neural networks is the introduction of Kolmogorov-Arnold Networks (KANs), inspired by the Kolmogorov-Arnold representation theorem.9 This theorem posits that any multivariate continuous function can be expressed as a finite composition of continuous functions of a single variable and the operation of addition. Unlike traditional Multi-Layer Perceptrons (MLPs) that employ fixed activation functions on their nodes ("neurons"), KANs feature learnable activation functions on their edges ("weights").9 This fundamental architectural difference allows KANs to potentially achieve higher accuracy and offer greater interpretability, particularly in tasks involving function fitting and scientific discovery, often with a more efficient use of parameters compared to MLPs.9

The integration of KANs into the TANN framework presents a compelling opportunity to enhance thermodynamic modeling capabilities. The flexible function approximation inherent in KANs could significantly improve the representation of thermodynamic potentials and evolution functions within TANNs. Furthermore, the enhanced interpretability associated with KANs might provide valuable insights into the complex thermodynamic relationships learned by the network. This report aims to provide expert guidance on implementing such an integrated approach, considering specific project objectives, constraints, and the latest advancements in both TANNs and KANs. The analysis will cover the architecture of TANNs, the user's project requirements, the suitability of various neural network architectures, a component-wise evaluation of KANs, the optimization of basis functions, specific applications like strain field extraction and temporal evolution modeling, data compression strategies, and finally, specific recommendations based on the current state of research.

## 2. Deconstructing Thermodynamically-Aware Neural Networks (TANNs)

The original Thermodynamically-Aware Neural Network (TANN) architecture, developed by Filippo Masi and Ioannis Stefanou, relies on an incremental formulation to model the behavior of materials.1 This approach typically involves two primary artificial neural networks. The first network takes as input the increments of strain, stresses, and internal variables at a given time step and predicts the evolution law for the internal state variables, thereby providing the updated internal state at the subsequent time step.1 This prediction, along with the strain at the next time step, is then fed into a second neural network to predict the free energy of the material.1 Crucially, the TANN framework utilizes automatic differentiation to compute the incremental stress and the mechanical dissipation rate based on fundamental thermodynamic principles.1 This methodology is particularly well-suited for modeling strain rate independent processes at the material point level.5 Prior work has demonstrated the capability of TANNs to predict the behavior of homogeneous materials with a high degree of thermodynamic consistency and accuracy.1

In the context of the original TANN architecture, the query specifically highlights the role of GELU (Gaussian Error Linear Unit) activations for learning the thermodynamic potential and the evolution function. GELU is an activation function that can be viewed as a smoother alternative to ReLU, where the input is weighted by its percentile based on the standard Gaussian cumulative distribution function.20 Research indicates that GELU has shown superior performance compared to other activation functions in various deep learning tasks.21 Its property of being differentiable 21 is essential for the automatic differentiation process employed in TANNs to enforce thermodynamic constraints. While the precise reasons for Masi and Stefanou's choice of GELU would necessitate a direct examination of their original work, its established effectiveness in deep networks and its smooth, differentiable nature likely played a significant role.20

The query also mentions the use of RELU-based autoencoders for encoding internal coordinates within the TANN framework. Autoencoders are a specific type of neural network architecture designed for unsupervised learning, aiming to learn efficient representations of input data, often for dimensionality reduction or feature extraction.22 They consist of an encoder that compresses the input into a lower-dimensional latent space (the internal coordinates in this context) and a decoder that attempts to reconstruct the original input from this compressed representation.1 RELU (Rectified Linear Unit) is a commonly used activation function within the layers of these autoencoders.24 The encoder, in this application, serves to map high-dimensional data, potentially representing the material's microstructure or current state, into a lower-dimensional set of internal variables that are crucial for describing its thermodynamic behavior.1 The decoder can then be used to reconstruct the original input from these learned internal coordinates.

A key aspect of the TANN framework is its ability to enforce thermodynamic consistency. By embedding the fundamental principles of thermodynamics, such as the Clausius-Duhem inequality, directly into the network's architecture and utilizing automatic differentiation to compute derivatives related to thermodynamic laws, TANNs ensure that the predicted stresses and dissipation rates adhere to the learned free energy.1 This inherent integration of physics into the learning process significantly reduces the reliance on vast amounts of training data and enhances the robustness and accuracy of the network's predictions, even when dealing with unseen data that may extend beyond the training dataset's range.1

## 3. Project Objectives and Constraints: Guiding the Implementation Strategy

The user's project outlines several specific objectives aimed at advancing thermodynamic modeling through the integration of TANNs and KANs. A primary goal is to accurately learn the thermodynamic potential, such as the Helmholtz free energy, which governs the material's equilibrium state and its capacity to do work.30 Another key objective is to extract strain fields from the material's geometry, potentially informed by synchrotron tomography data, by establishing a mapping from the learned thermodynamic potential (or related quantities) to the geometric configuration.8 This process explicitly needs to avoid the use of traditional FEM or FFT methods, suggesting a reliance on the function approximation capabilities of the neural network. Furthermore, the project aims to model the temporal evolution of the material's mechanical properties, such as its stress-strain response and stiffness, over time. This will be achieved using in-situ compression synchrotron tomography data to capture the evolving microstructure and its impact on macroscopic behavior.42 Finally, the project seeks to achieve efficient data compression of the internal coordinates that describe the material's state, aiming for a more compact representation than traditional methods while preserving essential information relevant to the material's thermodynamic and mechanical behavior.47

These ambitious objectives are subject to several critical constraints that will significantly influence the implementation strategy. Simplicity is paramount, requiring the minimization of the network's parameter count, particularly given the limited availability of training data. The project operates under the constraint of limited training data, necessitating the selection of architectures that can learn effectively from small datasets and exhibit good generalization capabilities. Computational efficiency is also a major concern, as the model must be trainable and runnable on a single NVIDIA RTX GPU within a reasonable timeframe. The desired performance is faster than traditional FEM simulations while maintaining a high degree of physical accuracy, a hallmark of the TANN framework. Lastly, the model must be capable of accounting for the multiscale behavior of the material, potentially by learning effective internal coordinates that represent the underlying microstructure or by employing architectures and basis functions inherently suited for multiscale representations.

The interplay between these objectives and constraints underscores the need for a carefully considered approach to integrating KANs into the TANN framework. The requirement for speed and physical accuracy, coupled with limitations in data and computational resources, suggests that a well-designed hybrid architecture emphasizing efficient representations and thermodynamically consistent learning will be crucial for the project's success.

## 4. Evaluating Neural Network Architectures for Modified TANN Components

To effectively address the project's objectives and constraints, a careful evaluation of different neural network architectures is necessary for each component of the modified TANN. Convolutional Neural Networks (CNNs) are primarily designed for processing structured spatial data like images.52 While synchrotron tomography data can be viewed as 3D images, CNNs might be more directly applicable to tasks like extracting geometric features or potentially strain fields from this data rather than learning thermodynamic potentials unless the input is spatially structured.54 Generative Adversarial Networks (GANs) are often used for generating new data samples by learning the underlying data distribution.55 While a GAN-based approach has been shown for translating geometry to fields 8, their direct suitability for learning thermodynamic potentials or efficient data compression of internal coordinates within a TANN framework might be less obvious compared to other architectures. Variational Autoencoders (VAEs) excel at learning probabilistic latent representations, making them suitable for dimensionality reduction, generative tasks, and potentially learning thermodynamic potentials as distributions.58 They could also be effective for learning the latent space of internal coordinates. Standard Artificial Neural Networks (ANNs), particularly MLPs, are known as universal function approximators.61 They have been traditionally employed in TANNs for learning thermodynamic potentials and evolution functions. However, for highly complex functions, they might require a larger number of parameters compared to KANs.9 Long Short-Term Memory networks (LSTMs) are specifically designed for processing sequential data 66, making them well-suited for modeling the temporal evolution of mechanical properties using time-series data from synchrotron tomography. Temporal KANs (TKANs) represent an extension of KANs designed for temporal modeling, combining the strengths of KANs and LSTMs.12

Given the project's focus on learning complex thermodynamic relationships and the constraints on simplicity and computational efficiency, Kolmogorov-Arnold Networks (KANs) emerge as a promising alternative to MLPs within the TANN framework. KANs offer the advantage of learnable activation functions on their edges, which can potentially lead to a more accurate and parameter-efficient representation of complex thermodynamic potentials and evolution functions compared to MLPs with fixed activation functions.9 Furthermore, the inherent interpretability of KANs could provide valuable insights into the learned thermodynamic relationships.9 Their demonstrated success in function fitting and solving partial differential equations 9 further supports their potential for enhancing the performance of TANNs. While different neural network architectures might be more suitable for specific components of the modified TANN (e.g., CNNs for initial processing of tomography data, LSTMs or TKANs for temporal modeling), KANs hold significant promise as a replacement for the core function approximation tasks traditionally handled by MLPs within the TANN framework.

## 5. KANs for Enhanced Thermodynamic Modeling: A Component-Wise Evaluation

Replacing MLPs with different variants of Kolmogorov-Arnold Networks (KANs) could offer distinct advantages for each component of the modified TANN workflow. For thermodynamic potential learning, original KANs utilizing a B-spline basis could provide a more accurate and parameter-efficient representation of the complex potential landscape compared to traditional MLPs.9 Additionally, fKAN (Fractional Kolmogorov-Arnold Network) with a Jacobi basis presents an interesting avenue due to the non-polynomial behavior and efficient derivative formulas associated with Jacobi polynomials.76 DeepOKAN (Deep Operator Network based on KANs) with a Gaussian RBF basis could also be explored, as Radial Basis Functions are known for their good approximation properties and potential for computational speed, especially in the context of operator learning.80 Similar considerations regarding the choice of KAN variant and basis function would apply to the task of evolution function learning, with the optimal selection likely depending on the specific characteristics of the function being learned.

For internal coordinate encoding, KAN-based autoencoders, employing either original KANs or their variants, could potentially learn more efficient and interpretable latent representations compared to RELU-based MLPs.9 Wav-KAN (Wavelet Kolmogorov-Arnold Network) with a wavelet basis appears particularly well-suited for strain field extraction. Wavelets' inherent multiresolution capabilities could effectively capture the spatial variations and potential discontinuities often observed in strain fields, especially near geometric features like holes and sharp edges.13 DeepOKAN also presents itself as a relevant option for strain field extraction as a neural operator capable of learning the direct mapping from geometry (or free energy) to the resulting strain fields.80

Modeling the temporal evolution of mechanical properties could greatly benefit from TKAN (Temporal Kolmogorov-Arnold Networks).12 TKAN is specifically designed for time series forecasting by integrating B-spline based KANs within an LSTM framework, allowing it to capture both complex functional relationships and temporal dependencies. For efficient data compression of internal coordinates, KAN-based autoencoders, potentially utilizing wavelet or B-spline basis functions, could offer improved compression ratios and better preservation of essential features compared to traditional autoencoders.9

However, it is crucial to consider the strengths and weaknesses of KANs compared to MLPs, as highlighted in the review by Shukla et al..75 The original KANs, particularly those based on B-splines, might exhibit lower accuracy and efficiency compared to well-tuned MLPs.75 While modified versions of KANs using low-order orthogonal polynomials can achieve comparable performance to Physics-Informed Neural Networks (PINNs) and DeepONet, they might suffer from a lack of robustness.75 KANs have shown superior performance in symbolic formula representation 16 but might require more training time and computational resources.98 Additionally, KANs might not perform as well as MLPs when the amount of training data is limited.98 These findings suggest that careful consideration of the specific task, potential use of modified KAN versions, and thorough hyperparameter tuning will be essential for successful implementation.

## 6. Optimizing Basis Functions for KAN Implementations in Thermodynamic Modeling

The selection of an appropriate basis function is paramount for the optimal performance of Kolmogorov-Arnold Networks (KANs) in thermodynamic modeling. Different basis functions offer varying trade-offs in terms of computational efficiency, density (the ability to approximate functions well), and their capacity to embed multiscale phenomena prevalent in mechanical data. B-splines are known for their efficient evaluation algorithms 100 and their ability to approximate smooth functions effectively as piecewise polynomials.105 They can also handle multiscale representations through techniques like grid refinement and hierarchical bases.109 Wavelets, on the other hand, benefit from the Fast Wavelet Transform (FWT) for rapid computation 112 and offer sparse representations, which can be advantageous for piecewise regular signals and capturing multiscale phenomena at different resolutions.115 B-spline wavelets are also specifically used for multiscale shape representation.122 Jacobi polynomials form a complete and dense basis for functions within a weighted Hilbert space 123 and possess fast algorithms for multi-dimensional transforms.124 Gaussian Radial Basis Functions (RBFs) are recognized as universal approximators for continuous functions.125 While they can be computationally intensive for large datasets and high dimensionality, methods like RBF-QR address stability issues 129, and DeepOKAN leverages RBFs for computational speedup.82 Hierarchical RBF networks are also specifically designed for multiscale approximation.132

Considering the need for fast computation, B-splines and wavelets (with the FWT) appear particularly promising. For achieving dense and accurate function approximation, Jacobi polynomials and RBFs are strong candidates. When it comes to embedding the multiscale nature of mechanical data, B-splines (especially in conjunction with wavelets) and wavelets themselves stand out. The optimal choice of basis function for each KAN implementation within the modified TANN will necessitate a careful consideration of these properties and the specific demands of the task, balancing computational efficiency with the required accuracy and the ability to represent phenomena across multiple scales.

## 7. KANs for Strain Field Extraction from Complex Geometries

Extracting strain fields from complex geometries without relying on traditional FEM or FFT methods presents a unique challenge that could potentially be addressed by leveraging the function approximation capabilities of Kolmogorov-Arnold Networks (KANs) with carefully chosen basis functions. Wav-KAN, utilizing a wavelet basis, holds significant promise for this task. Wavelets are particularly adept at handling localized features and discontinuities, which are often characteristic of strain fields around geometric singularities like holes and sharp edges.13 The multiresolution analysis offered by wavelets allows for the capture of strain variations at different scales, potentially providing a detailed representation of the strain field. DeepOKAN, employing a Gaussian RBF basis, also presents a compelling option. As a neural operator, DeepOKAN is designed to learn mappings between function spaces, which could be highly effective for learning the complex relationship between the material's free energy (or geometry) and the resulting strain field.80 The meshless nature of RBFs is particularly advantageous for handling complex geometries without the need for traditional meshing.

Original KANs, using a B-spline basis, could also be suitable for this application, especially if a sufficiently fine grid is employed to represent the geometry. B-splines are widely used in geometric modeling and possess the ability to represent complex shapes with a degree of smoothness.104 fKAN, with its Jacobi basis, might also be explored, as Jacobi polynomials can represent a variety of functions and could potentially handle the boundary conditions associated with complex geometries effectively.146 The ultimate choice of KAN variant and basis function will likely depend on the specific complexities of the geometries involved, the desired level of accuracy in the strain field extraction, and the computational resources available.

## 8. Modeling Temporal Evolution of Mechanical Properties with KANs

For modeling the temporal evolution of mechanical properties using in-situ compression synchrotron tomography data, Temporal Kolmogorov-Arnold Networks (TKANs) stand out as a particularly suitable KAN variant.12 TKANs are specifically designed to handle sequential data and integrate the function approximation capabilities of KANs with the memory retention of Long Short-Term Memory (LSTM) networks. The B-spline basis typically used in TKANs can provide a smooth and continuous representation of the evolving mechanical properties over time.

While TKAN appears to be the most directly applicable KAN variant for temporal modeling, other KAN architectures could potentially be adapted by incorporating a time dimension into the input. The choice of basis function for these adaptations would depend on the specific characteristics of the temporal evolution being modeled. For instance, if the evolution involves rapid changes or transient behavior in mechanical properties, Wav-KAN with its wavelet basis might be advantageous due to wavelets' ability to capture both smooth and abrupt variations over time.115 The general ability of different basis functions (B-splines, wavelets, Jacobi polynomials, RBFs) to capture temporal evolution hinges on their capacity to accurately and efficiently represent time-dependent functions. B-splines and RBFs are well-suited for modeling smooth temporal changes, whereas wavelets can handle a broader range of temporal behaviors. Jacobi polynomials could be effective if the temporal evolution can be adequately represented by a polynomial series.

## 9. Efficient Data Compression of Internal Coordinates: KANs vs. Autoencoders

Achieving efficient data compression of internal coordinates is crucial for managing the data generated in thermodynamic modeling. Kolmogorov-Arnold Network (KAN)-based autoencoders present a promising alternative to traditional RELU-based autoencoders for this task.9 Research suggests that KAN-based autoencoders can achieve competitive performance in terms of reconstruction accuracy, indicating their potential for effective data compression.87 Given the potential for KANs to be more parameter-efficient than MLPs for representing complex functions 9, it is conceivable that KAN-based autoencoders could achieve similar or better compression with a lower parameter count. Furthermore, the choice of basis function within a KAN-based autoencoder can significantly impact the efficiency of the encoding. For instance, using a wavelet basis could lead to sparse representations of the internal coordinates, as wavelets are known for their ability to provide sparse approximations for certain types of signals.115 Alternatively, a B-spline basis might offer a smooth and compact representation of the internal coordinate space.

An interesting possibility to consider is whether the internal coordinates could directly represent the mapping from geometry to the strain field. If this were the case, the autoencoder would be learning a compressed representation of this functional mapping. The latent space would then encode the essential parameters required to generate the strain field from a given geometric input. This alternative interpretation could favor KAN variants that are particularly adept at learning mappings between functions or spaces, such as DeepOKAN, which is designed for neural operator learning, or KANs employing basis functions well-suited for representing fields, like wavelets for spatially varying data. The optimal choice of network architecture and basis function would then depend on the complexity and specific characteristics of the strain field mapping itself. For highly complex mappings, KANs with flexible basis functions like B-splines or wavelets might be preferred. If the mapping exhibits properties related to underlying physical laws, basis functions that can inherently incorporate these properties, such as Jacobi polynomials in certain contexts, could prove advantageous.

## 10. Recommendations for a Modified TANN Implementation with KANs

Based on the preceding analysis, specific recommendations can be made for the architecture of each component in the modified TANN implementation, including the choice of KAN variant and basis function. For thermodynamic potential learning, exploring fKAN with a Jacobi basis is recommended due to its non-polynomial nature and potential for incorporating physical constraints. Original KANs with a B-spline basis also present a viable option for smooth function approximation. Similarly, for evolution function learning, fKAN or Original KANs with Jacobi or B-spline bases respectively are good starting points, with the final choice depending on the complexity of the evolution being modeled. For internal coordinate encoding, a KAN-based autoencoder utilizing a wavelet basis is suggested due to the potential for sparse representations and efficient encoding of complex microstructural information. Strain field extraction could benefit significantly from Wav-KAN with a wavelet basis to capture spatial variations and handle complex geometries. DeepOKAN with a Gaussian RBF basis is another strong candidate for directly learning the mapping from free energy to strain fields. For modeling the temporal evolution of mechanical properties, TKAN with B-spline KANs integrated within the LSTM framework is the most directly recommended architecture, leveraging its design for time series forecasting. Finally, for data compression, KAN-based autoencoders, potentially with either wavelet or B-spline basis functions, are recommended, with the choice depending on the desired compression characteristics (sparsity vs. smoothness).

These recommendations are justified by considering the objectives and constraints of the project, as well as the inherent properties of the different KAN variants and basis functions. The use of fKAN and Original KANs for thermodynamic potential and evolution function learning aims to provide accurate and potentially parameter-efficient representations. A KAN-based autoencoder with a wavelet basis for internal coordinate encoding seeks to achieve efficient compression of complex data. Wav-KAN and DeepOKAN are suggested for strain field extraction due to their capabilities in handling spatial variations and learning complex mappings without relying on traditional numerical methods. TKAN is recommended for temporal evolution modeling due to its specific design for sequential data. The choice of KAN-based autoencoders for data compression aims to improve upon traditional methods.

This hybrid TANN-KAN architecture, with the judicious selection of KAN variants and basis functions for each component, is designed to address the need for thermodynamic consistency, computational efficiency, performance, and the ability to handle multiscale behavior with limited training data. The inherent structure of TANN ensures thermodynamic consistency, while KANs' potential for parameter efficiency and the use of fast basis functions like wavelets can contribute to computational efficiency and speed. Basis functions such as wavelets and B-splines are well-suited for representing multiscale behavior, and the physics-informed nature of TANNs can help in learning effectively from limited training data.

## 11. Leveraging Existing Research: Insights from Key Papers

The recommendations provided are further supported by insights from the mentioned research papers. Liu et al.'s work on original KANs 9 highlights their potential as a powerful function approximator with learnable activations on edges, offering a departure from traditional MLPs. Aghaei's development of fKAN 76 demonstrates the benefits of using fractional Jacobi basis functions for improved accuracy and training speed in various tasks, including regression and solving differential equations, which are relevant to thermodynamic potential and evolution function learning. Genet and Inzirillo's introduction of TKAN 12 underscores its specific suitability for temporal modeling by effectively combining the strengths of KANs and LSTMs, making it ideal for capturing the evolution of mechanical properties over time. Bozorgasl and Chen's Wav-KAN 13 showcases the advantages of integrating wavelet basis functions into KANs for enhanced interpretability and performance, particularly in capturing both high and low-frequency components, which is crucial for accurately representing spatially varying fields like strain. Abueidda's work on DeepOKAN 80 demonstrates the potential of using KANs with Gaussian RBFs in a deep operator network framework for efficiently solving mechanics problems and learning mappings between function spaces, which is highly relevant for strain field extraction and potentially for learning thermodynamic potentials as operators. Finally, Shukla et al.'s comprehensive comparison between MLPs and KANs 9 provides a balanced perspective, highlighting the potential drawbacks of original KANs and the promise of modified versions, as well as the important considerations regarding computational cost and data requirements.

## 12. Conclusion and Future Directions

In conclusion, the integration of Kolmogorov-Arnold Networks (KANs) into Thermodynamically-Aware Neural Networks (TANNs) holds significant potential for advancing the field of thermodynamic modeling. The recommendations outlined in this report, including the use of fKAN for thermodynamic potential learning, Wav-KAN or DeepOKAN for strain field extraction, TKAN for temporal evolution modeling, and KAN-based autoencoders for data compression, aim to leverage the unique strengths of different KAN variants and basis functions to address the specific objectives and constraints of the user's project. This hybrid approach seeks to combine the thermodynamic consistency inherent in TANNs with the enhanced accuracy, potential parameter efficiency, and interpretability offered by KANs.

While the proposed approach is promising, several challenges and future research directions warrant consideration. The computational cost associated with training KANs, particularly for large-scale problems, could be a limiting factor, necessitating the exploration of efficient implementations and optimization techniques. The sensitivity of KANs to hyperparameter settings might require careful tuning to achieve optimal performance for specific thermodynamic modeling tasks. Further research is needed to fully explore the potential of different basis functions, including B-spline wavelets and NURBS (Non-Uniform Rational B-Splines) as mentioned in the initial conversation, within the KAN framework for thermodynamic applications. Investigating the interpretability aspects of KANs in the context of learned thermodynamic potentials and evolution functions could yield valuable insights into the underlying physical relationships. Finally, applying the proposed hybrid TANN-KAN architecture to real-world thermodynamic modeling problems and rigorously comparing its performance with traditional methods and other machine learning approaches will be a crucial step in validating its effectiveness and identifying its limitations.

#### Sources des citations

1. Thermodynamics-based artificial neural networks (TANN) and constitutive modeling, consulté le avril 1, 2025, [https://www.youtube.com/watch?v=p6UJ03P6LUY](https://www.youtube.com/watch?v=p6UJ03P6LUY)
    
2. [2108.13137] Multiscale modeling of inelastic materials with Thermodynamics-based Artificial Neural Networks (TANN) - arXiv, consulté le avril 1, 2025, [https://arxiv.org/abs/2108.13137](https://arxiv.org/abs/2108.13137)
    
3. Thermodynamics-based Artificial Neural Networks (TANN) for multiscale modeling of materials with inelastic microstructure - ResearchGate, consulté le avril 1, 2025, [https://www.researchgate.net/publication/354235107_Thermodynamics-based_Artificial_Neural_Networks_TANN_for_multiscale_modeling_of_materials_with_inelastic_microstructure](https://www.researchgate.net/publication/354235107_Thermodynamics-based_Artificial_Neural_Networks_TANN_for_multiscale_modeling_of_materials_with_inelastic_microstructure)
    
4. (PDF) Physics‐Informed and Thermodynamics‐Based Neural Networks - ResearchGate, consulté le avril 1, 2025, [https://www.researchgate.net/publication/384844431_Physics-informed_and_thermodynamics-based_neural_networks](https://www.researchgate.net/publication/384844431_Physics-informed_and_thermodynamics-based_neural_networks)
    
5. [2005.12183] Thermodynamics-based Artificial Neural Networks for constitutive modeling, consulté le avril 1, 2025, [https://arxiv.org/abs/2005.12183](https://arxiv.org/abs/2005.12183)
    
6. (PDF) Thermodynamics-based Artificial Neural Networks for constitutive modeling, consulté le avril 1, 2025, [https://www.researchgate.net/publication/341640155_Thermodynamics-based_Artificial_Neural_Networks_for_constitutive_modeling](https://www.researchgate.net/publication/341640155_Thermodynamics-based_Artificial_Neural_Networks_for_constitutive_modeling)
    
7. (PDF) Thermodynamics-based Artificial Neural Networks for constitutive modeling, consulté le avril 1, 2025, [https://www.researchgate.net/publication/346898697_Thermodynamics-based_Artificial_Neural_Networks_for_constitutive_modeling](https://www.researchgate.net/publication/346898697_Thermodynamics-based_Artificial_Neural_Networks_for_constitutive_modeling)
    
8. Deep learning model to predict complex stress and strain fields in hierarchical composites, consulté le avril 1, 2025, [https://pmc.ncbi.nlm.nih.gov/articles/PMC8034856/](https://pmc.ncbi.nlm.nih.gov/articles/PMC8034856/)
    
9. KAN: Kolmogorov–Arnold Networks | OpenReview, consulté le avril 1, 2025, [https://openreview.net/forum?id=Ozo7qJ5vZi](https://openreview.net/forum?id=Ozo7qJ5vZi)
    
10. The Math Behind KAN - Kolmogorov-Arnold Networks | Towards Data Science, consulté le avril 1, 2025, [https://towardsdatascience.com/the-math-behind-kan-kolmogorov-arnold-networks-7c12a164ba95/](https://towardsdatascience.com/the-math-behind-kan-kolmogorov-arnold-networks-7c12a164ba95/)
    
11. KAN: Kolmogorov-Arnold Networks | Ziming Liu | MIT 2024 - YouTube, consulté le avril 1, 2025, [https://www.youtube.com/watch?v=ljgaYuYAQyY](https://www.youtube.com/watch?v=ljgaYuYAQyY)
    
12. TKAN: Temporal Kolmogorov-Arnold Networks - arXiv, consulté le avril 1, 2025, [https://arxiv.org/pdf/2405.07344](https://arxiv.org/pdf/2405.07344)
    
13. Wav-KAN: Wavelet Kolmogorov-Arnold Networks - arXiv, consulté le avril 1, 2025, [https://arxiv.org/pdf/2405.12832](https://arxiv.org/pdf/2405.12832)
    
14. Understanding Kolmogorov Arnold Networks (KAN) | TDS Archive - Medium, consulté le avril 1, 2025, [https://medium.com/data-science/kolmogorov-arnold-networks-kan-e317b1b4d075](https://medium.com/data-science/kolmogorov-arnold-networks-kan-e317b1b4d075)
    
15. (PDF) A Survey on Kolmogorov-Arnold Network - ResearchGate, consulté le avril 1, 2025, [https://www.researchgate.net/publication/385721625_A_Survey_on_Kolmogorov-Arnold_Network](https://www.researchgate.net/publication/385721625_A_Survey_on_Kolmogorov-Arnold_Network)
    
16. A comprehensive and FAIR comparison between MLP and KAN representations for differential equations and operator networks - Semantic search for arXiv papers with AI, consulté le avril 1, 2025, [https://axi.lims.ac.uk/paper/2406.02917](https://axi.lims.ac.uk/paper/2406.02917)
    
17. GitHub - mintisan/awesome-kan: A comprehensive collection of KAN(Kolmogorov-Arnold Network), consulté le avril 1, 2025, [https://github.com/mintisan/awesome-kan](https://github.com/mintisan/awesome-kan)
    
18. Material modeling via Thermodynamics-based Artificial Neural Networks - Frank Nielsen, consulté le avril 1, 2025, [https://franknielsen.github.io/SPIG-LesHouches2020/Masi-SPIGL2020.pdf](https://franknielsen.github.io/SPIG-LesHouches2020/Masi-SPIGL2020.pdf)
    
19. [PDF] Thermodynamics-based Artiﬁcial Neural Networks for constitutive modeling | Semantic Scholar, consulté le avril 1, 2025, [https://www.semanticscholar.org/paper/Thermodynamics-based-Arti%EF%AC%81cial-Neural-Networks-for/6aa9fdef24cc8faf61cae9f09e3278b5f75d9935](https://www.semanticscholar.org/paper/Thermodynamics-based-Arti%EF%AC%81cial-Neural-Networks-for/6aa9fdef24cc8faf61cae9f09e3278b5f75d9935)
    
20. GELU Explained - Gaussian Error Linear Units - Papers With Code, consulté le avril 1, 2025, [https://paperswithcode.com/method/gelu](https://paperswithcode.com/method/gelu)
    
21. Research Article GELU Activation Function in Deep Learning: A Comprehensive Mathematical Analysis and Performance - arXiv, consulté le avril 1, 2025, [https://arxiv.org/pdf/2305.12073](https://arxiv.org/pdf/2305.12073)
    
22. Autoencoders - Part 1 - About Objects, consulté le avril 1, 2025, [https://www.aboutobjects.com/2024/01/05/autoencoders-part-1/](https://www.aboutobjects.com/2024/01/05/autoencoders-part-1/)
    
23. How Autoencoders Work: Intro and UseCases - Kaggle, consulté le avril 1, 2025, [https://www.kaggle.com/code/shivamb/how-autoencoders-work-intro-and-usecases](https://www.kaggle.com/code/shivamb/how-autoencoders-work-intro-and-usecases)
    
24. Dimensionality Reduction Using Deep Learning: Autoencoder - SOCR, consulté le avril 1, 2025, [https://socr.umich.edu/HTML5/ABIDE_Autoencoder/](https://socr.umich.edu/HTML5/ABIDE_Autoencoder/)
    
25. Autoencoder Based Residual Deep Networks for Robust Regression Prediction and Spatiotemporal Estimation - arXiv, consulté le avril 1, 2025, [https://arxiv.org/pdf/1812.11262](https://arxiv.org/pdf/1812.11262)
    
26. (PDF) Evolution TANN and the identification of internal variables and evolution equations in solid mechanics - ResearchGate, consulté le avril 1, 2025, [https://www.researchgate.net/publication/368546973_Evolution_TANN_and_the_identification_of_internal_variables_and_evolution_equations_in_solid_mechanics](https://www.researchgate.net/publication/368546973_Evolution_TANN_and_the_identification_of_internal_variables_and_evolution_equations_in_solid_mechanics)
    
27. Understanding AutoEncoders with an example: A step-by-step tutorial - Medium, consulté le avril 1, 2025, [https://medium.com/towards-data-science/understanding-autoencoders-with-an-example-a-step-by-step-tutorial-693c3a4e9836](https://medium.com/towards-data-science/understanding-autoencoders-with-an-example-a-step-by-step-tutorial-693c3a4e9836)
    
28. Introduction to Autoencoders - Medium, consulté le avril 1, 2025, [https://medium.com/@sidharth.ss/introduction-to-autoencoders-90b6443c000c](https://medium.com/@sidharth.ss/introduction-to-autoencoders-90b6443c000c)
    
29. Using Autoencoders for Feature Selection - Hex, consulté le avril 1, 2025, [https://hex.tech/blog/autoencoders-for-feature-selection/](https://hex.tech/blog/autoencoders-for-feature-selection/)
    
30. Thermodynamic Potentials: Meaning, Examples, Applications - Vaia, consulté le avril 1, 2025, [https://www.vaia.com/en-us/explanations/engineering/engineering-thermodynamics/thermodynamic-potentials/](https://www.vaia.com/en-us/explanations/engineering/engineering-thermodynamics/thermodynamic-potentials/)
    
31. (PDF) Explaining Thermodynamic Potential to Undergraduates - ResearchGate, consulté le avril 1, 2025, [https://www.researchgate.net/publication/384635750_Explaining_Thermodynamic_Potential_to_Undergraduates](https://www.researchgate.net/publication/384635750_Explaining_Thermodynamic_Potential_to_Undergraduates)
    
32. Chapter 5 Thermodynamic potentials, consulté le avril 1, 2025, [https://itp.uni-frankfurt.de/~gros/Vorlesungen/TD/5_Thermodynamic_potentials.pdf](https://itp.uni-frankfurt.de/~gros/Vorlesungen/TD/5_Thermodynamic_potentials.pdf)
    
33. Thermodynamic potentials - FutureLearn, consulté le avril 1, 2025, [https://www.futurelearn.com/info/courses/thermodynamics/0/steps/25348](https://www.futurelearn.com/info/courses/thermodynamics/0/steps/25348)
    
34. Thermodynamic potential - Wikipedia, consulté le avril 1, 2025, [https://en.wikipedia.org/wiki/Thermodynamic_potential](https://en.wikipedia.org/wiki/Thermodynamic_potential)
    
35. Lecture 8: Thermodynamic potentials - ESM Intranet Site, consulté le avril 1, 2025, [https://sites.esm.psu.edu/~vfm5153/TSM/lecture8.html](https://sites.esm.psu.edu/~vfm5153/TSM/lecture8.html)
    
36. Physics 32.7 Thermodynamic Potentials (1 of 25) Introduction - YouTube, consulté le avril 1, 2025, [https://www.youtube.com/watch?v=myzdxa-A75I](https://www.youtube.com/watch?v=myzdxa-A75I)
    
37. Studieavsnitt BSPH2002 Thermodynamic potentials 2021–2023 | Kurser | Studietjänsten, consulté le avril 1, 2025, [https://studies.helsinki.fi/kurser/studieavsnitt/hy-CU-128607392-2021-08-01](https://studies.helsinki.fi/kurser/studieavsnitt/hy-CU-128607392-2021-08-01)
    
38. Reconstructing intragranular strain fields in polycrystalline materials from scanning 3DXRD data - PMC - PubMed Central, consulté le avril 1, 2025, [https://pmc.ncbi.nlm.nih.gov/articles/PMC7133059/](https://pmc.ncbi.nlm.nih.gov/articles/PMC7133059/)
    
39. Machine-Learning Workflow for Fracture Geometry Characterization Using High-Resolution Distributed Strain Sensing During Well Production - ResearchGate, consulté le avril 1, 2025, [https://www.researchgate.net/publication/384201174_Machine-Learning_Workflow_for_Fracture_Geometry_Characterization_Using_High-Resolution_Distributed_Strain_Sensing_During_Well_Production](https://www.researchgate.net/publication/384201174_Machine-Learning_Workflow_for_Fracture_Geometry_Characterization_Using_High-Resolution_Distributed_Strain_Sensing_During_Well_Production)
    
40. Tutorial: Strain calculation — SPAM documentation, consulté le avril 1, 2025, [https://www.spam-project.dev/docs/tutorials/tutorial-07-strain.html](https://www.spam-project.dev/docs/tutorials/tutorial-07-strain.html)
    
41. Full-Field Strain Reconstruction Using Uniaxial Strain Measurements: Application to Damage Detection - MDPI, consulté le avril 1, 2025, [https://www.mdpi.com/2076-3417/11/4/1681](https://www.mdpi.com/2076-3417/11/4/1681)
    
42. Mechanical Property Evolution in Lead Free Solders Subjected to Various Thermal Exposure Profiles - AUETD, consulté le avril 1, 2025, [https://etd.auburn.edu/handle/10415/9543](https://etd.auburn.edu/handle/10415/9543)
    
43. Temporal evolution of both premotor and motor cortical tuning properties reflect changes in limb biomechanics - PubMed Central, consulté le avril 1, 2025, [https://pmc.ncbi.nlm.nih.gov/articles/PMC4416622/](https://pmc.ncbi.nlm.nih.gov/articles/PMC4416622/)
    
44. (PDF) Temporal evolution of skeletal regenerated tissue: What can mechanical investigation add to biological? - ResearchGate, consulté le avril 1, 2025, [https://www.researchgate.net/publication/44644387_Temporal_evolution_of_skeletal_regenerated_tissue_What_can_mechanical_investigation_add_to_biological](https://www.researchgate.net/publication/44644387_Temporal_evolution_of_skeletal_regenerated_tissue_What_can_mechanical_investigation_add_to_biological)
    
45. Evolution of Physical, Thermal, and Mechanical Properties of Poly(methyl Methacrylate)-Based Elium Thermoplastic Polymer During Polymerization - ACS Publications, consulté le avril 1, 2025, [https://pubs.acs.org/doi/10.1021/acs.jpcc.4c04061](https://pubs.acs.org/doi/10.1021/acs.jpcc.4c04061)
    
46. Temporal evolution of mechanical stimuli from vascular remodeling in response to the severity and duration of aortic coarctation in a preclinical model, consulté le avril 1, 2025, [https://pmc.ncbi.nlm.nih.gov/articles/PMC10205817/](https://pmc.ncbi.nlm.nih.gov/articles/PMC10205817/)
    
47. Lossy Compression of Scientific Data: Applications Constrains and Requirements NSF FZ Project Sarasota Workshop Report - arXiv, consulté le avril 1, 2025, [https://arxiv.org/html/2503.20031v1](https://arxiv.org/html/2503.20031v1)
    
48. Efficient Compression of Sparse Accelerator Data Using Implicit Neural Representations and Importance Sampling - arXiv, consulté le avril 1, 2025, [https://arxiv.org/html/2412.01754v1](https://arxiv.org/html/2412.01754v1)
    
49. Foldcomp: a library and format for compressing and indexing large protein structure sets | Bioinformatics | Oxford Academic, consulté le avril 1, 2025, [https://academic.oup.com/bioinformatics/article/39/4/btad153/7085592](https://academic.oup.com/bioinformatics/article/39/4/btad153/7085592)
    
50. An Efficient Data Compression Model Based on Spatial Clustering and Principal Component Analysis in Wireless Sensor Networks - MDPI, consulté le avril 1, 2025, [https://www.mdpi.com/1424-8220/15/8/19443](https://www.mdpi.com/1424-8220/15/8/19443)
    
51. (PDF) Efficient Data Compression in Perception and Perceptual Memory - ResearchGate, consulté le avril 1, 2025, [https://www.researchgate.net/publication/340897280_Efficient_data_compression_in_perception_and_perceptual_memory](https://www.researchgate.net/publication/340897280_Efficient_data_compression_in_perception_and_perceptual_memory)
    
52. Convolutional neural network - Wikipedia, consulté le avril 1, 2025, [https://en.wikipedia.org/wiki/Convolutional_neural_network](https://en.wikipedia.org/wiki/Convolutional_neural_network)
    
53. A Comprehensive Review of Deep Learning: Architectures, Recent Advances, and Applications - MDPI, consulté le avril 1, 2025, [https://www.mdpi.com/2078-2489/15/12/755](https://www.mdpi.com/2078-2489/15/12/755)
    
54. Scalable spherical CNNs for scientific applications - Google Research, consulté le avril 1, 2025, [https://research.google/blog/scalable-spherical-cnns-for-scientific-applications/](https://research.google/blog/scalable-spherical-cnns-for-scientific-applications/)
    
55. Entropy-Maximized Generative Adversarial Network (EM-GAN) Based on the Thermodynamic Principle of Entropy Increase | IIETA, consulté le avril 1, 2025, [https://www.iieta.org/journals/ts/paper/10.18280/ts.410641](https://www.iieta.org/journals/ts/paper/10.18280/ts.410641)
    
56. PeaceGAN: A GAN-Based Multi-Task Learning Method for SAR Target Image Generation with a Pose Estimator and an Auxiliary Classifier - MDPI, consulté le avril 1, 2025, [https://www.mdpi.com/2072-4292/13/19/3939](https://www.mdpi.com/2072-4292/13/19/3939)
    
57. Evaluating Performance of Different Generative Adversarial Networks for Large-Scale Building Power Demand Prediction - ResearchGate, consulté le avril 1, 2025, [https://www.researchgate.net/publication/361355133_Evaluating_Performance_of_Different_Generative_Adversarial_Networks_for_Large-Scale_Building_Power_Demand_Prediction](https://www.researchgate.net/publication/361355133_Evaluating_Performance_of_Different_Generative_Adversarial_Networks_for_Large-Scale_Building_Power_Demand_Prediction)
    
58. Variational Autoencoder (VAE) - Iterate.ai, consulté le avril 1, 2025, [https://www.iterate.ai/ai-glossary/what-is-variational-autoencoder-vae](https://www.iterate.ai/ai-glossary/what-is-variational-autoencoder-vae)
    
59. Variational Autoencoders (VAEs) - by Aymen Boukhari - Medium, consulté le avril 1, 2025, [https://medium.com/@aymne011/variational-autoencoders-vaes-24f5da384a9d](https://medium.com/@aymne011/variational-autoencoders-vaes-24f5da384a9d)
    
60. Variational Autoencoders (VAEs) Made Simple & How To Tutorial - Spot Intelligence, consulté le avril 1, 2025, [https://spotintelligence.com/2023/12/27/variational-autoencoders-vae/](https://spotintelligence.com/2023/12/27/variational-autoencoders-vae/)
    
61. Prediction of equations of state of molecular liquids by an artificial neural network, consulté le avril 1, 2025, [https://www.scielo.org.mx/scielo.php?pid=S0035-001X2022000600019&script=sci_arttext](https://www.scielo.org.mx/scielo.php?pid=S0035-001X2022000600019&script=sci_arttext)
    
62. Thermodynamics-Informed Neural Networks for the Design of Solar Collectors: An Application on Water Heating in the Highland Areas of the Andes - MDPI, consulté le avril 1, 2025, [https://www.mdpi.com/1996-1073/17/19/4978](https://www.mdpi.com/1996-1073/17/19/4978)
    
63. Evaluation of the Suitability of Using Artificial Neural Networks in Assessing the Effectiveness of Greywater Heat Exchangers - MDPI, consulté le avril 1, 2025, [https://www.mdpi.com/2071-1050/16/7/2790](https://www.mdpi.com/2071-1050/16/7/2790)
    
64. TURBOMACHINERY DESIGN: CHECKING ARTIFICIAL NEURAL NETWORKS SUITABILITY FOR DESIGN AUTOMATION | Proceedings of the Design Society | Cambridge Core, consulté le avril 1, 2025, [https://www.cambridge.org/core/journals/proceedings-of-the-design-society/article/turbomachinery-design-checking-artificial-neural-networks-suitability-for-design-automation/CE80462B62F2AA712D5F544D902608BC](https://www.cambridge.org/core/journals/proceedings-of-the-design-society/article/turbomachinery-design-checking-artificial-neural-networks-suitability-for-design-automation/CE80462B62F2AA712D5F544D902608BC)
    
65. TURBOMACHINERY DESIGN: CHECKING ARTIFICIAL NEURAL NETWORKS SUITABILITY FOR DESIGN AUTOMATION - Cambridge University Press & Assessment, consulté le avril 1, 2025, [https://www.cambridge.org/core/services/aop-cambridge-core/content/view/CE80462B62F2AA712D5F544D902608BC/S2732527X23003668a.pdf/turbomachinery-design-checking-artificial-neural-networks-suitability-for-design-automation.pdf](https://www.cambridge.org/core/services/aop-cambridge-core/content/view/CE80462B62F2AA712D5F544D902608BC/S2732527X23003668a.pdf/turbomachinery-design-checking-artificial-neural-networks-suitability-for-design-automation.pdf)
    
66. Learning to filter: Snow data assimilation using a Long Short-Term Memory network - EGUsphere, consulté le avril 1, 2025, [https://egusphere.copernicus.org/preprints/2025/egusphere-2025-423/egusphere-2025-423.pdf](https://egusphere.copernicus.org/preprints/2025/egusphere-2025-423/egusphere-2025-423.pdf)
    
67. An LSTM neural network prediction model of ultra-short-term transformer winding hotspot temperature - AIP Publishing, consulté le avril 1, 2025, [https://pubs.aip.org/aip/adv/article/15/3/035103/3337851/An-LSTM-neural-network-prediction-model-of-ultra](https://pubs.aip.org/aip/adv/article/15/3/035103/3337851/An-LSTM-neural-network-prediction-model-of-ultra)
    
68. Load Forecasting for Households and Energy Communities: Are Deep Learning Models Worth the Effort? - arXiv, consulté le avril 1, 2025, [https://arxiv.org/html/2501.05000v1](https://arxiv.org/html/2501.05000v1)
    
69. Time series analysis and long short-term memory (LSTM) network prediction of BPV current density - RSC Publishing, consulté le avril 1, 2025, [https://pubs.rsc.org/en/content/articlehtml/2021/ee/d0ee02970j](https://pubs.rsc.org/en/content/articlehtml/2021/ee/d0ee02970j)
    
70. Potential Analysis of the Attention-Based LSTM Model in Ultra-Short-Term Forecasting of Building HVAC Energy Consumption - Frontiers, consulté le avril 1, 2025, [https://www.frontiersin.org/journals/energy-research/articles/10.3389/fenrg.2021.730640/full](https://www.frontiersin.org/journals/energy-research/articles/10.3389/fenrg.2021.730640/full)
    
71. remigenet/TKAN: TKAN: Temporal Kolmogorov-Arnold Networks - GitHub, consulté le avril 1, 2025, [https://github.com/remigenet/TKAN](https://github.com/remigenet/TKAN)
    
72. TKAN: Temporal Kolmogorov-Arnold Networks | AI Research Paper Details - AIModels.fyi, consulté le avril 1, 2025, [https://www.aimodels.fyi/papers/arxiv/tkan-temporal-kolmogorov-arnold-networks](https://www.aimodels.fyi/papers/arxiv/tkan-temporal-kolmogorov-arnold-networks)
    
73. Unveiling Temporal Kolmogorov–Arnold Networks (TKAN): A Mathematical Journey into Advanced Time Series Forecasting | by Bruno Muñoz Marcos | Medium, consulté le avril 1, 2025, [https://medium.com/@brunoynobruno/unveiling-temporal-kolmogorov-arnold-networks-tkan-journey-into-advanced-time-forecasting-2cf7c272965b](https://medium.com/@brunoynobruno/unveiling-temporal-kolmogorov-arnold-networks-tkan-journey-into-advanced-time-forecasting-2cf7c272965b)
    
74. Temporal Kolmogorov-Arnold Networks (TKAN) - ResearchGate, consulté le avril 1, 2025, [https://www.researchgate.net/figure/Temporal-Kolmogorov-Arnold-Networks-TKAN_fig1_381158057](https://www.researchgate.net/figure/Temporal-Kolmogorov-Arnold-Networks-TKAN_fig1_381158057)
    
75. [2406.02917] A comprehensive and FAIR comparison between MLP and KAN representations for differential equations and operator networks - arXiv, consulté le avril 1, 2025, [https://arxiv.org/abs/2406.02917](https://arxiv.org/abs/2406.02917)
    
76. Implementation of Fractional Kolmogorov-Arnold Network (fKAN) - GitHub, consulté le avril 1, 2025, [https://github.com/alirezaafzalaghaei/fKAN](https://github.com/alirezaafzalaghaei/fKAN)
    
77. fKAN: Fractional Kolmogorov-Arnold Networks with trainable Jacobi basis functions, consulté le avril 1, 2025, [https://www.researchgate.net/publication/387966801_fKAN_Fractional_Kolmogorov-Arnold_Networks_with_trainable_Jacobi_basis_functions](https://www.researchgate.net/publication/387966801_fKAN_Fractional_Kolmogorov-Arnold_Networks_with_trainable_Jacobi_basis_functions)
    
78. Fractional Kolmogorov-Arnold Networks (fKANs) | by Alireza Afzal Aghaei - Medium, consulté le avril 1, 2025, [https://medium.com/@alirezaafzalaghaei/fractional-kolmogorov-arnold-networks-fkans-edf713da5425](https://medium.com/@alirezaafzalaghaei/fractional-kolmogorov-arnold-networks-fkans-edf713da5425)
    
79. fKAN: Fractional Kolmogorov-Arnold Networks with trainable Jacobi basis functions - arXiv, consulté le avril 1, 2025, [https://arxiv.org/html/2406.07456v1](https://arxiv.org/html/2406.07456v1)
    
80. DeepOKAN: Deep Operator Network Based on Kolmogorov Arnold Networks for Mechanics Problems - arXiv, consulté le avril 1, 2025, [https://arxiv.org/html/2405.19143v1](https://arxiv.org/html/2405.19143v1)
    
81. [2405.19143] DeepOKAN: Deep Operator Network Based on Kolmogorov Arnold Networks for Mechanics Problems - arXiv, consulté le avril 1, 2025, [https://arxiv.org/abs/2405.19143](https://arxiv.org/abs/2405.19143)
    
82. DeepOKAN: Deep Operator Network Based on Kolmogorov Arnold Networks for Mechanics Problems - ResearchGate, consulté le avril 1, 2025, [https://www.researchgate.net/publication/380974166_DeepOKAN_Deep_Operator_Network_Based_on_Kolmogorov_Arnold_Networks_for_Mechanics_Problems](https://www.researchgate.net/publication/380974166_DeepOKAN_Deep_Operator_Network_Based_on_Kolmogorov_Arnold_Networks_for_Mechanics_Problems)
    
83. DeepOKAN: Deep Operator Network Based on Kolmogorov Arnold Networks for Mechanics Problems - NASA/ADS, consulté le avril 1, 2025, [https://ui.adsabs.harvard.edu/abs/2024arXiv240519143A/abstract](https://ui.adsabs.harvard.edu/abs/2024arXiv240519143A/abstract)
    
84. DeepOKAN: Deep Operator Network Based on Kolmogorov Arnold Networks for Mechanics Problems - arXiv, consulté le avril 1, 2025, [https://arxiv.org/html/2405.19143v3](https://arxiv.org/html/2405.19143v3)
    
85. Illustration of the DeepOKAN. ϕ t and ϕ b represent the activation... - ResearchGate, consulté le avril 1, 2025, [https://www.researchgate.net/figure/llustration-of-the-DeepOKAN-ph-t-and-ph-b-represent-the-activation-functions-corresponding_fig4_380974166](https://www.researchgate.net/figure/llustration-of-the-DeepOKAN-ph-t-and-ph-b-represent-the-activation-functions-corresponding_fig4_380974166)
    
86. Kolmogorov-Arnold Networks: Key Developments and Uses - Article (Preprint v1) by Bochra Hadj Kilani | Qeios, consulté le avril 1, 2025, [https://www.qeios.com/read/7NNCAA](https://www.qeios.com/read/7NNCAA)
    
87. Kolmogorov-Arnold Network Autoencoders - arXiv, consulté le avril 1, 2025, [https://arxiv.org/html/2410.02077v1](https://arxiv.org/html/2410.02077v1)
    
88. (PDF) Kolmogorov-Arnold Network Autoencoders - ResearchGate, consulté le avril 1, 2025, [https://www.researchgate.net/publication/384631226_Kolmogorov-Arnold_Network_Autoencoders](https://www.researchgate.net/publication/384631226_Kolmogorov-Arnold_Network_Autoencoders)
    
89. SekiroRong/KAN-AutoEncoder: KAE - GitHub, consulté le avril 1, 2025, [https://github.com/SekiroRong/KAN-AutoEncoder](https://github.com/SekiroRong/KAN-AutoEncoder)
    
90. Kolmogorov-Arnold Network Autoencoders | AI Research Paper Details - AIModels.fyi, consulté le avril 1, 2025, [https://www.aimodels.fyi/papers/arxiv/kolmogorov-arnold-network-autoencoders](https://www.aimodels.fyi/papers/arxiv/kolmogorov-arnold-network-autoencoders)
    
91. [2408.02694] KAN based Autoencoders for Factor Models - arXiv, consulté le avril 1, 2025, [https://arxiv.org/abs/2408.02694](https://arxiv.org/abs/2408.02694)
    
92. Wav-KAN: Wavelet Kolmogorov-Arnold Networks - ChatPaper, consulté le avril 1, 2025, [https://chatpaper.com/chatpaper/paper/21963](https://chatpaper.com/chatpaper/paper/21963)
    
93. Wav-KAN: Wavelet Kolmogorov-Arnold Networks - GitHub, consulté le avril 1, 2025, [https://github.com/zavareh1/Wav-KAN](https://github.com/zavareh1/Wav-KAN)
    
94. (PDF) Wav-KAN: Wavelet Kolmogorov-Arnold Networks - ResearchGate, consulté le avril 1, 2025, [https://www.researchgate.net/publication/380756810_Wav-KAN_Wavelet_Kolmogorov-Arnold_Networks](https://www.researchgate.net/publication/380756810_Wav-KAN_Wavelet_Kolmogorov-Arnold_Networks)
    
95. arxiv.org, consulté le avril 1, 2025, [https://arxiv.org/abs/2405.12832](https://arxiv.org/abs/2405.12832)
    
96. (PDF) Kolmogorov–Arnold-Informed neural network: A physics-informed deep learning framework for solving forward and inverse problems based on Kolmogorov–Arnold Networks - ResearchGate, consulté le avril 1, 2025, [https://www.researchgate.net/publication/387620036_Kolmogorov-Arnold-Informed_neural_network_A_physics-informed_deep_learning_framework_for_solving_forward_and_inverse_problems_based_on_Kolmogorov-Arnold_Networks](https://www.researchgate.net/publication/387620036_Kolmogorov-Arnold-Informed_neural_network_A_physics-informed_deep_learning_framework_for_solving_forward_and_inverse_problems_based_on_Kolmogorov-Arnold_Networks)
    
97. arxiv.org, consulté le avril 1, 2025, [https://arxiv.org/abs/2405.07344](https://arxiv.org/abs/2405.07344)
    
98. A Comprehensive Survey on Kolmogorov Arnold Networks (KAN) - arXiv, consulté le avril 1, 2025, [https://arxiv.org/html/2407.11075](https://arxiv.org/html/2407.11075)
    
99. (PDF) A comprehensive and FAIR comparison between MLP and KAN representations for differential equations and operator networks - ResearchGate, consulté le avril 1, 2025, [https://www.researchgate.net/publication/381190536_A_comprehensive_and_FAIR_comparison_between_MLP_and_KAN_representations_for_differential_equations_and_operator_networks](https://www.researchgate.net/publication/381190536_A_comprehensive_and_FAIR_comparison_between_MLP_and_KAN_representations_for_differential_equations_and_operator_networks)
    
100. (PDF) Efficient evaluation of triangular B-splines - ResearchGate, consulté le avril 1, 2025, [https://www.researchgate.net/publication/27701728_Efficient_evaluation_of_triangular_B-splines](https://www.researchgate.net/publication/27701728_Efficient_evaluation_of_triangular_B-splines)
    
101. Efficient Derivative Computation for Cumulative B-Splines on Lie Groups, consulté le avril 1, 2025, [https://cvg.cit.tum.de/_media/spezial/bib/sommer19spline.pdf](https://cvg.cit.tum.de/_media/spezial/bib/sommer19spline.pdf)
    
102. In computational dealings with splines, the question of representation is of primary importance. For splines of fixed order on a - Stanford University, consulté le avril 1, 2025, [https://web.stanford.edu/class/cme324/classics/deboor.pdf](https://web.stanford.edu/class/cme324/classics/deboor.pdf)
    
103. ICES REPORT 18-22 Multi-degree B-splines: Algorithmic computation and properties - Oden Institute, consulté le avril 1, 2025, [https://www.oden.utexas.edu/media/reports/2018/1822.pdf](https://www.oden.utexas.edu/media/reports/2018/1822.pdf)
    
104. www.stat.cmu.edu, consulté le avril 1, 2025, [https://www.stat.cmu.edu/~brian/valerie/617-2022/617-2021/0%20-%20nonparametric%20methods/splines/Matrix%20Method...%20(Ismail,%20IEEE).pdf](https://www.stat.cmu.edu/~brian/valerie/617-2022/617-2021/0%20-%20nonparametric%20methods/splines/Matrix%20Method...%20\(Ismail,%20IEEE\).pdf)
    
105. Chapter 2 B-Splines - Rice Statistics, consulté le avril 1, 2025, [https://www.stat.rice.edu/stat/RIMS2/Ch.2.pdf](https://www.stat.rice.edu/stat/RIMS2/Ch.2.pdf)
    
106. Discrete B-Spline Approximation in a Variety of Norms 1 Introduction - CiteSeerX, consulté le avril 1, 2025, [https://citeseerx.ist.psu.edu/document?repid=rep1&type=pdf&doi=de4c3fb7025a7290e217220c1bac5bcf550873ea](https://citeseerx.ist.psu.edu/document?repid=rep1&type=pdf&doi=de4c3fb7025a7290e217220c1bac5bcf550873ea)
    
107. B-Splines and Spline Approximation, consulté le avril 1, 2025, [https://www.mat.uniroma2.it/~speleers/cime2017/material/notes_lyche.pdf](https://www.mat.uniroma2.it/~speleers/cime2017/material/notes_lyche.pdf)
    
108. Adaptive Nonparametric Density Estimation with B-Spline Bases, consulté le avril 1, 2025, [https://www.mdpi.com/2227-7390/11/2/291](https://www.mdpi.com/2227-7390/11/2/291)
    
109. B-spline grid refinement in the multi-scale approach. - ResearchGate, consulté le avril 1, 2025, [https://www.researchgate.net/figure/B-spline-grid-refinement-in-the-multi-scale-approach_fig1_260432409](https://www.researchgate.net/figure/B-spline-grid-refinement-in-the-multi-scale-approach_fig1_260432409)
    
110. Finite Element Methods with B-Splines | SIAM Publications Library, consulté le avril 1, 2025, [https://epubs.siam.org/doi/10.1137/1.9780898717532](https://epubs.siam.org/doi/10.1137/1.9780898717532)
    
111. Multiscale NURBS curves on the sphere and ellipsoid - University of Calgary, consulté le avril 1, 2025, [https://giv.cpsc.ucalgary.ca/pdf/MultiscaleNURBS.pdf](https://giv.cpsc.ucalgary.ca/pdf/MultiscaleNURBS.pdf)
    
112. Fast Wavelet Transform (FWT) Algorithm - MathWorks, consulté le avril 1, 2025, [https://www.mathworks.com/help/wavelet/ug/fast-wavelet-transform-fwt-algorithm.html](https://www.mathworks.com/help/wavelet/ug/fast-wavelet-transform-fwt-algorithm.html)
    
113. Fast wavelet transform – Knowledge and References - Taylor & Francis, consulté le avril 1, 2025, [https://taylorandfrancis.com/knowledge/Engineering_and_technology/Industrial_engineering_%26_manufacturing/Fast_wavelet_transform/](https://taylorandfrancis.com/knowledge/Engineering_and_technology/Industrial_engineering_%26_manufacturing/Fast_wavelet_transform/)
    
114. Fast Wavelet Transform | PDF | Wavelet | Functional Analysis - Scribd, consulté le avril 1, 2025, [https://www.scribd.com/document/661992353/Fast-wavelet-transform](https://www.scribd.com/document/661992353/Fast-wavelet-transform)
    
115. Wavelets and multiscale phenomena in computational combustion | Request PDF, consulté le avril 1, 2025, [https://www.researchgate.net/publication/226897788_Wavelets_and_multiscale_phenomena_in_computational_combustion](https://www.researchgate.net/publication/226897788_Wavelets_and_multiscale_phenomena_in_computational_combustion)
    
116. Multiresolution analysis - Wikipedia, consulté le avril 1, 2025, [https://en.wikipedia.org/wiki/Multiresolution_analysis](https://en.wikipedia.org/wiki/Multiresolution_analysis)
    
117. AN OVERVIEW OF WAVELET BASED MULTIRESOLUTION ANALYSES Contents. - GitHub Pages, consulté le avril 1, 2025, [https://cm-bell-labs.github.io/who/wim/papers/overview.pdf](https://cm-bell-labs.github.io/who/wim/papers/overview.pdf)
    
118. Spherical Wavelets: Efficiently Representing Functions on the Sphere - Caltech Multi-Res Modeling Group, consulté le avril 1, 2025, [https://multires.caltech.edu/pubs/sphwave.pdf](https://multires.caltech.edu/pubs/sphwave.pdf)
    
119. Wavelet Bases, consulté le avril 1, 2025, [https://www.di.ens.fr/~mallat/College/WaveletTourChap7.pdf](https://www.di.ens.fr/~mallat/College/WaveletTourChap7.pdf)
    
120. Wavelets and Multiresolution Analysis - YouTube, consulté le avril 1, 2025, [https://www.youtube.com/watch?v=y7KLbd7n75g](https://www.youtube.com/watch?v=y7KLbd7n75g)
    
121. en.wikipedia.org, consulté le avril 1, 2025, [https://en.wikipedia.org/wiki/Wavelet#:~:text=A%20wavelet%20is%20a%20mathematical,resolution%20that%20matches%20its%20scale.](https://en.wikipedia.org/wiki/Wavelet#:~:text=A%20wavelet%20is%20a%20mathematical,resolution%20that%20matches%20its%20scale.)
    
122. Multiscale curvature-based shape representation using B-spline ..., consulté le avril 1, 2025, [https://pubmed.ncbi.nlm.nih.gov/18267433/](https://pubmed.ncbi.nlm.nih.gov/18267433/)
    
123. arxiv.org, consulté le avril 1, 2025, [https://arxiv.org/pdf/2410.01009](https://arxiv.org/pdf/2410.01009)
    
124. Fast Algorithms for the Multi-dimensional Jacobi Polynomial Transform - arXiv, consulté le avril 1, 2025, [https://arxiv.org/pdf/1901.07275](https://arxiv.org/pdf/1901.07275)
    
125. Radial Basis Function Interpolation | by Natsnoyuki AI Lab - Medium, consulté le avril 1, 2025, [https://medium.com/@natsunoyuki/radial-basis-function-interpolation-e1152476758e](https://medium.com/@natsunoyuki/radial-basis-function-interpolation-e1152476758e)
    
126. Review Article Using Radial Basis Function Networks for Function Approximation and Classification - NC State ISE, consulté le avril 1, 2025, [https://ise.ncsu.edu/wp-content/uploads/sites/9/2022/01/Using-RBF-for-Function-Approximation-and-Classfication.pdf](https://ise.ncsu.edu/wp-content/uploads/sites/9/2022/01/Using-RBF-for-Function-Approximation-and-Classfication.pdf)
    
127. [Literature Review] Gaussian RBFNet: Gaussian Radial Basis Functions for Fast and Accurate Representation and Reconstruction of Neural Fields - Moonlight, consulté le avril 1, 2025, [https://www.themoonlight.io/review/gaussian-rbfnet-gaussian-radial-basis-functions-for-fast-and-accurate-representation-and-reconstruction-of-neural-fields](https://www.themoonlight.io/review/gaussian-rbfnet-gaussian-radial-basis-functions-for-fast-and-accurate-representation-and-reconstruction-of-neural-fields)
    
128. Radial Basis Functions Definition | DeepAI, consulté le avril 1, 2025, [https://deepai.org/machine-learning-glossary-and-terms/radial-basis-function](https://deepai.org/machine-learning-glossary-and-terms/radial-basis-function)
    
129. (PDF) Stable Computations with Gaussian Radial Basis Functions, consulté le avril 1, 2025, [https://www.researchgate.net/publication/220411597_Stable_Computations_with_Gaussian_Radial_Basis_Functions](https://www.researchgate.net/publication/220411597_Stable_Computations_with_Gaussian_Radial_Basis_Functions)
    
130. stable computations with gaussian radial basis functions - University of Colorado Boulder, consulté le avril 1, 2025, [https://www.colorado.edu/amath/sites/default/files/attached-files/siscmanuscript.pdf](https://www.colorado.edu/amath/sites/default/files/attached-files/siscmanuscript.pdf)
    
131. STABLE EVALUATION OF GAUSSIAN RBF INTERPOLANTS 1. Introduction. It is well-known that the standard or direct approach to interpo, consulté le avril 1, 2025, [http://math.iit.edu/~fass/StableGaussianRBFs.pdf](http://math.iit.edu/~fass/StableGaussianRBFs.pdf)
    
132. (PDF) Multiscale approximation with hierarchical radial basis ..., consulté le avril 1, 2025, [https://www.researchgate.net/publication/3303343_Multiscale_approximation_with_hierarchical_radial_basis_functions_networks](https://www.researchgate.net/publication/3303343_Multiscale_approximation_with_hierarchical_radial_basis_functions_networks)
    
133. (PDF) Generalized multiscale radial basis function networks - ResearchGate, consulté le avril 1, 2025, [https://www.researchgate.net/publication/5854064_Generalized_multiscale_radial_basis_function_networks](https://www.researchgate.net/publication/5854064_Generalized_multiscale_radial_basis_function_networks)
    
134. Sparse Representations - A Wavelet Tour of Signal Processing, consulté le avril 1, 2025, [https://wavelet-tour.github.io/files/05-Ch01-P374370.pdf](https://wavelet-tour.github.io/files/05-Ch01-P374370.pdf)
    
135. Wavelet - Wikipedia, consulté le avril 1, 2025, [https://en.wikipedia.org/wiki/Wavelet](https://en.wikipedia.org/wiki/Wavelet)
    
136. Gaussian Radial Basis Functions for Fast and Accurate Representation and Reconstruction of Neural Fields - arXiv, consulté le avril 1, 2025, [https://arxiv.org/html/2503.06762v1](https://arxiv.org/html/2503.06762v1)
    
137. Reconstruction and Representation of 3D Objects with Radial Basis Functions, consulté le avril 1, 2025, [https://www.cs.jhu.edu/~misha/Fall05/Papers/carr01.pdf](https://www.cs.jhu.edu/~misha/Fall05/Papers/carr01.pdf)
    
138. Radial basis function - Wikipedia, consulté le avril 1, 2025, [https://en.wikipedia.org/wiki/Radial_basis_function](https://en.wikipedia.org/wiki/Radial_basis_function)
    
139. b-spline basis sets: Topics by Science.gov, consulté le avril 1, 2025, [https://www.science.gov/topicpages/b/b-spline+basis+sets](https://www.science.gov/topicpages/b/b-spline+basis+sets)
    
140. b-spline basis functions: Topics by Science.gov, consulté le avril 1, 2025, [https://www.science.gov/topicpages/b/b-spline+basis+functions](https://www.science.gov/topicpages/b/b-spline+basis+functions)
    
141. Finite Element Methods with B-Splines | SIAM Publications Library, consulté le avril 1, 2025, [https://epubs.siam.org/doi/book/10.1137/1.9780898717532](https://epubs.siam.org/doi/book/10.1137/1.9780898717532)
    
142. B-spline - Wikipedia, consulté le avril 1, 2025, [https://en.wikipedia.org/wiki/B-spline](https://en.wikipedia.org/wiki/B-spline)
    
143. B-spline Basis Functions: Definition, consulté le avril 1, 2025, [https://pages.mtu.edu/~shene/COURSES/cs3621/NOTES/spline/B-spline/bspline-basis.html](https://pages.mtu.edu/~shene/COURSES/cs3621/NOTES/spline/B-spline/bspline-basis.html)
    
144. 1.4.2 B-spline curve - MIT, consulté le avril 1, 2025, [https://web.mit.edu/hyperbook/Patrikalakis-Maekawa-Cho/node17.html](https://web.mit.edu/hyperbook/Patrikalakis-Maekawa-Cho/node17.html)
    
145. en.wikipedia.org, consulté le avril 1, 2025, [https://en.wikipedia.org/wiki/B-spline#:~:text=In%20numerical%20analysis%2C%20a%20B,spline%20functions%20of%20that%20degree.](https://en.wikipedia.org/wiki/B-spline#:~:text=In%20numerical%20analysis%2C%20a%20B,spline%20functions%20of%20that%20degree.)
    
146. Jacobi Polynomials via Pictures - Penn Math, consulté le avril 1, 2025, [https://www2.math.upenn.edu/~yeya/pizza_2020-09-11.pdf](https://www2.math.upenn.edu/~yeya/pizza_2020-09-11.pdf)
    
147. 3.2 Jacobi Polynomials 3.2.1 Basic Properties - LSEC, consulté le avril 1, 2025, [https://lsec.cc.ac.cn/~hyu/teaching/shonm2013/STWchap3.2p.pdf](https://lsec.cc.ac.cn/~hyu/teaching/shonm2013/STWchap3.2p.pdf)
    
148. Jacobi polynomials - Wikipedia, consulté le avril 1, 2025, [https://en.wikipedia.org/wiki/Jacobi_polynomials](https://en.wikipedia.org/wiki/Jacobi_polynomials)
    
149. (PDF) A Review on the Properties of Jacobi Polynomials. - ResearchGate, consulté le avril 1, 2025, [https://www.researchgate.net/publication/380040485_A_Review_on_the_Properties_of_Jacobi_Polynomials](https://www.researchgate.net/publication/380040485_A_Review_on_the_Properties_of_Jacobi_Polynomials)
    
150. Jacobi Polynomials and Some Related Functions - Mariana Marčoková and Vladimír Guldan - ResearchGate, consulté le avril 1, 2025, [https://www.researchgate.net/profile/M-Marcokova/publication/294287596_Jacobi_Polynomials_and_Some_Related_Functions/links/5d4e911da6fdcc370a89e153/Jacobi-Polynomials-and-Some-Related-Functions.pdf](https://www.researchgate.net/profile/M-Marcokova/publication/294287596_Jacobi_Polynomials_and_Some_Related_Functions/links/5d4e911da6fdcc370a89e153/Jacobi-Polynomials-and-Some-Related-Functions.pdf)
    
151. Jacobi Polynomial -- from Wolfram MathWorld, consulté le avril 1, 2025, [https://mathworld.wolfram.com/JacobiPolynomial.html](https://mathworld.wolfram.com/JacobiPolynomial.html)
    
152. Hyper-sparsity of the density matrix in a wavelet representation - NASA ADS, consulté le avril 1, 2025, [https://ui.adsabs.harvard.edu/abs/arXiv:cond-mat%2F9806069](https://ui.adsabs.harvard.edu/abs/arXiv:cond-mat%2F9806069)
    
153. Wavelet Scattering - MathWorks, consulté le avril 1, 2025, [https://www.mathworks.com/help/wavelet/ug/wavelet-scattering.html](https://www.mathworks.com/help/wavelet/ug/wavelet-scattering.html)
    
154. Wavelet Families - MathWorks, consulté le avril 1, 2025, [https://www.mathworks.com/help/wavelet/ug/wavelet-families-additional-discussion.html](https://www.mathworks.com/help/wavelet/ug/wavelet-families-additional-discussion.html)
    
155. Kolmogorov-Arnold Networks for Genomic Tasks | bioRxiv, consulté le avril 1, 2025, [https://www.biorxiv.org/content/10.1101/2024.12.08.627375v1.full-text](https://www.biorxiv.org/content/10.1101/2024.12.08.627375v1.full-text)
    
156. An intrusion detection model based on Convolutional Kolmogorov-Arnold Networks - PMC, consulté le avril 1, 2025, [https://pmc.ncbi.nlm.nih.gov/articles/PMC11733237/](https://pmc.ncbi.nlm.nih.gov/articles/PMC11733237/)
    
157. Kolmogorov-Arnold Networks for Genomic Tasks - bioRxiv, consulté le avril 1, 2025, [https://www.biorxiv.org/content/10.1101/2024.12.08.627375v1.full.pdf](https://www.biorxiv.org/content/10.1101/2024.12.08.627375v1.full.pdf)
    
158. ‪Khemraj Shukla‬ - ‪Google Scholar‬, consulté le avril 1, 2025, [https://scholar.google.com/citations?user=XMWXf8sAAAAJ&hl=en](https://scholar.google.com/citations?user=XMWXf8sAAAAJ&hl=en)
    
159. The curse of dimensionality of the Kolmogorov–Arnold neural network - MathOverflow, consulté le avril 1, 2025, [https://mathoverflow.net/questions/473269/the-curse-of-dimensionality-of-the-kolmogorov-arnold-neural-network](https://mathoverflow.net/questions/473269/the-curse-of-dimensionality-of-the-kolmogorov-arnold-neural-network)
    
160. jdtoscano94/Learning-Scientific_Machine_Learning_Residual_Based_Attention_PINNs_PIKANs_DeepONets: Physics Informed Machine Learning Tutorials (Pytorch and Jax) - GitHub, consulté le avril 1, 2025, [https://github.com/jdtoscano94/Learning-Scientific_Machine_Learning_Residual_Based_Attention_PINNs_PIKANs_DeepONets](https://github.com/jdtoscano94/Learning-Scientific_Machine_Learning_Residual_Based_Attention_PINNs_PIKANs_DeepONets)
    
161. From PINNs to PIKANs: Recent Advances in Physics-Informed Machine Learning - arXiv, consulté le avril 1, 2025, [https://arxiv.org/html/2410.13228v1](https://arxiv.org/html/2410.13228v1)
    
162. Deep neural operators as accurate surrogates for shape optimization - Scientific Computing and Imaging Institute, consulté le avril 1, 2025, [https://www.sci.utah.edu/publications/Shu2023b/shukla.pdf](https://www.sci.utah.edu/publications/Shu2023b/shukla.pdf)