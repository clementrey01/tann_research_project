
## 1. Introduction

Basis functions constitute a fundamental element in the representation and approximation of functions across various domains of science and engineering, including the burgeoning field of Kernel Approximation Networks (KANs). KANs, a type of neural network architecture, leverage basis functions within their activation units to model intricate relationships present in data. The selection of an appropriate basis function is paramount, as it directly impacts the network's performance concerning accuracy, computational speed, and interpretability. This report aims to provide a comprehensive and in-depth analysis of four prominent types of basis functions: B-splines, Jacobi basis, wavelets, and Gaussian Radial Basis Functions (RBFs). The analysis will specifically focus on their mathematical definitions, key properties, computational efficiency, density characteristics (their ability to approximate functions), and their unique strengths in representing multiscale phenomena, particularly within the context of mechanical data. The subsequent sections of this report will delve into each of these basis function types, followed by a comparative discussion to guide the selection process for KAN network applications.

## 2. B-spline Basis Functions

### 2.1 Mathematical Definition and Properties

B-splines, short for basis splines, are piecewise polynomial functions that are defined by their degree and a sequence of non-decreasing values known as knots.1 These knots divide the domain of the B-spline into intervals, and the polynomial segments that constitute the B-spline are joined at these knot locations. The order of a B-spline is typically denoted as (n), and the degree of the polynomial segments is (n-1).2 For a B-spline of degree (p), it is defined over (p+2) knot locations.2 Knot vectors can be either uniform, where the spacing between consecutive knots is constant, or non-uniform, allowing for more flexibility in defining the shape of the spline.2

The construction of B-spline basis functions is often achieved using the Cox-de Boor recursion formula.2 This recursive definition starts with B-splines of degree zero, which are piecewise constant functions. For a given knot sequence (t_0, t_1, \ldots, t_m), the B-spline basis function of degree zero, (B_{i,0}(t)), is defined as 1 if (t_i \leq t < t_{i+1}) and 0 otherwise.2 Higher-degree B-splines are then defined recursively using the formula:

This recursive formulation allows for the construction of smooth, higher-order polynomial segments from simpler, lower-order ones, with the knot values playing a crucial role in determining the shape and continuity of the resulting spline.2

B-splines possess several key properties that make them particularly useful in various applications. Local support is a defining characteristic, meaning each B-spline basis function (B_{i,p}(t)) is non-zero only over the interval (t_i, t_{i+p+1})), which is determined by (p+2) consecutive knots.1 The number of knots directly influences the extent of this support. This localized activity implies that changes made to the spline in one region only affect the basis functions and consequently the shape within that specific interval, leaving other parts of the spline unchanged.1 This property is highly advantageous for computational efficiency and provides localized control in shape design.2

Another important property is non-negativity: B-spline basis functions are always greater than or equal to zero for all values of (t).5 Furthermore, they satisfy the partition of unity property, where the sum of all B-spline basis functions at any point (t) in the domain is equal to one.2 This ensures that when B-splines are used as blending functions for control points, the resulting curve or surface lies within the convex hull formed by these control points, providing a predictable and stable method for shape manipulation.2

B-splines also exhibit desirable continuity and differentiability properties. A B-spline of degree (p) maintains continuity up to degree (p-k) at a knot of multiplicity (k).2 This means that if all the knots associated with a B-spline are distinct (multiplicity 1), the spline and its derivatives up to order (p-1) are continuous. However, if a knot appears multiple times, the degree of continuity at that point is reduced. This ability to control the smoothness of the spline by adjusting knot multiplicity offers a powerful tool for representing shapes with varying degrees of smoothness, including sharp corners or creases.2

B-splines serve as a basis for spline spaces, meaning any spline function of a given degree and knot vector can be expressed as a linear combination of the B-spline basis functions of that same degree and knot vector.2 This property is fundamental to their use in representing and manipulating spline curves and surfaces. Additionally, B-splines are closely related to control points, often referred to as de Boor points, which influence the shape of the spline. Properties such as geometry invariance (shape remains the same under translation and rotation) and end-point tangency (for clamped splines, where end knots have multiplicity equal to the order) further enhance their utility in geometric modeling.7 Clamped B-splines, where the first and last control points coincide with the endpoints of the curve, are achieved by repeating the end knots (p) times for a B-spline of degree (p).7

### 2.2 Computational Efficiency

The computational efficiency of B-splines is significantly enhanced by their local support property. Algorithms like de Boor's algorithm efficiently evaluate B-splines at a given point by only considering the (p+1) basis functions that are non-zero over the relevant knot span for a B-spline of degree (p).2 This localized computation avoids unnecessary evaluations of basis functions that are zero, leading to substantial savings in computational time, especially for complex splines with a large number of basis functions.

Furthermore, the evaluation of time derivatives of B-splines can be performed efficiently. For a spline of order (k), the computation of time derivatives can be achieved with (O(k)) matrix operations using recurrence relations, which is a significant improvement over methods with (O(k^2)) complexity.8 This efficiency is crucial in applications such as dynamic simulations or trajectory optimization where the derivatives of the represented function are frequently required.8

Differentiation of B-splines also benefits from their recursive definition. The derivative of a B-spline of degree (p) can be expressed as a linear combination of B-splines of degree (p-1) defined on a related knot vector.7 This relationship allows for the efficient computation of derivatives, which is essential for various tasks, including shape analysis, optimization, and solving differential equations.7 The existence of these computationally lean methods for evaluation and differentiation makes B-splines particularly attractive for applications where speed is critical, such as in KAN networks used for real-time mechanical simulations.2

### 2.3 Density Properties

B-splines possess excellent function approximation capabilities, allowing for the accurate representation of smooth curves and surfaces with a relatively small number of control points.2 The degree of the B-spline directly influences the smoothness of the approximation and the order of convergence. Higher-degree B-splines can generally provide a more accurate representation for a given number of control points.

The placement of knots plays a crucial role in achieving optimal density for a limited number of basis functions. Non-uniform knot vectors offer the advantage of allowing a higher concentration of control points in regions where more detail or rapid changes in the function occur, thus improving the local approximation capability.10 This adaptability makes non-uniform B-splines particularly useful for representing complex shapes and functions with varying levels of detail.

B-splines are also employed in density estimation, where a density function can be approximated by a linear combination of B-spline basis functions with non-negative coefficients that sum to one under integration.10 However, the selection of the bandwidth, which corresponds to the knot spacing, is a challenging aspect in density estimation using B-splines.10 The ability of B-splines to provide good function approximation with a limited number of parameters is highly beneficial for KAN networks, as it can lead to more parsimonious models with improved generalization properties.2

### 2.4 Representation of Multiscale Phenomena in Mechanical Data

B-splines are well-suited for representing the complex geometries and shapes commonly encountered in mechanical data, as evidenced by their extensive use in Computer-Aided Design (CAD) and Finite Element Methods (FEM).4 Their piecewise polynomial nature allows for the flexible modeling of intricate shapes, and their smoothness properties ensure continuity in the representation, which is often a requirement in mechanical analyses.

The local refinement capability of B-splines, achieved through knot insertion, is particularly valuable for representing multiscale phenomena.7 By adding more knots in specific regions of the domain, the resolution of the B-spline representation can be increased locally without affecting the rest of the spline.7 This allows for the efficient representation of both coarse, large-scale features and fine, small-scale details within the same model. For instance, in the analysis of a mechanical component, a coarser B-spline representation might capture the overall shape, while local knot insertion around a critical area, such as a stress concentration, can provide the necessary resolution to accurately model the local behavior.14

Furthermore, the concept of hierarchical B-splines has been developed to explicitly address multiscale analysis.12 These hierarchical structures allow for the efficient representation of data at different levels of detail, enabling multiresolution analysis and adaptive refinement strategies that are crucial for capturing phenomena spanning multiple scales. The use of B-spline wavelets for multiscale curvature-based shape representation further highlights the connection between B-splines and wavelet analysis in addressing multiscale problems.15 The ability of B-splines to be adapted to different geometric domains, such as spherical surfaces, also underscores their versatility in representing complex mechanical systems.16

### 2.5 Strengths and Weaknesses of B-splines

|   |   |   |
|---|---|---|
|Feature|Strengths|Weaknesses|
|Fast Computation|Local support leads to efficient evaluation (de Boor's algorithm). Efficient computation of derivatives.|Implementation and management of knot vectors can be complex.|
|Density|Good function approximation with a limited number of control points. Flexibility in knot placement (non-uniform) for optimal local density.||
|Multiscale Rep.|Local refinement through knot insertion allows for increased resolution in specific regions. Hierarchical B-splines for multiscale analysis. Well-established in CAD/CAM and FEM.|Boundary conditions may require special treatment (e.g., clamping).|

## 3. Jacobi Polynomial Basis Functions

### 3.1 Mathematical Definition and Properties

Jacobi polynomials, denoted by (P_n^{(\alpha, \beta)}(x)), form a class of classical orthogonal polynomials defined on the interval ([-1, 1]) with respect to the weight function (w(x) = (1-x)^\alpha (1+x)^\beta), where (\alpha > -1) and (\beta > -1) are parameters.17 These parameters dictate the specific type of Jacobi polynomial and influence its properties, particularly its behavior near the boundaries of the interval ([-1, 1]).

Jacobi polynomials can be defined using Rodrigues' formula:

P_{n}^{(\alpha ,\beta )}(z)={\frac {(-1)^{n}}{2^{n}n!}}(1-z)^{-\alpha }(1+z)^{-\beta }{\frac {d^{n}}{dz^{n}}}\left{(1-z)^{\alpha }(1+z)^{\beta }\left(1-z^{2}\right)^{n}\right}

or via the hypergeometric function:

P_{n}^{(\alpha ,\beta )}(z)={\frac {(\alpha +1){n}}{n!}},{}{2}F_{1}\left(-n,1+\alpha +\beta +n;\alpha +1;{\tfrac {1}{2}}(1-z)\right)

where ((a)_n) is the Pochhammer symbol representing the rising factorial.17

A fundamental property of Jacobi polynomials is their orthogonality with respect to the weight function (w(x)) over the interval ([-1, 1]):

\int_{-1}^{1} (1-x)^\alpha (1+x)^\beta P_m^{(\alpha, \beta)}(x) P_n^{(\alpha, \beta)}(x) dx = \gamma_n \delta_{mn}

where (\gamma_n) is a normalization constant and (\delta_{mn}) is the Kronecker delta, which is 1 if (m = n) and 0 otherwise.17 This orthogonality is crucial for representing functions as a series expansion in terms of Jacobi polynomials.

Jacobi polynomials satisfy a three-term recurrence relation, which allows for the efficient computation of higher-order polynomials from lower-order ones:

for (n \geq 2), with initial conditions (P_0^{(\alpha, \beta)}(x) = 1) and (P_1^{(\alpha, \beta)}(x) = (\alpha + \beta + 2)x/2 + (\alpha - \beta)/2).18

Jacobi polynomials encompass several important special cases, including Legendre polynomials (when (\alpha = \beta = 0)), Chebyshev polynomials of the first and second kind (when (\alpha = \beta = -1/2) and (\alpha = \beta = 1/2), respectively), and Gegenbauer or Ultraspherical polynomials (when (\alpha = \beta)).17 This generality makes the study of Jacobi polynomials highly relevant, as their properties can often be reduced to those of these more specific polynomial families.22 They also exhibit a symmetry relation: (P_n^{(\alpha, \beta)}(-x) = (-1)^n P_n^{(\beta, \alpha)}(x)).18 Furthermore, Jacobi polynomials are eigenfunctions of a singular Sturm-Liouville differential equation.17

### 3.2 Computational Efficiency

Jacobi polynomials can be evaluated efficiently using their three-term recurrence relation, which requires a constant number of arithmetic operations per polynomial degree.18 This makes the computation of Jacobi polynomials of moderate degree relatively fast.

The evaluation of derivatives of Jacobi polynomials can be achieved through various methods. One approach involves transforming the Jacobi polynomial to the Bernstein basis and then applying differentiation matrices.23 This method is reported to be simple and efficient.24 Another efficient way to compute derivatives is through the derivative relation: (\partial_x P_n^{(\alpha, \beta)}(x) = \frac{1}{2}(n+\alpha+\beta+1) P_{n-1}^{(\alpha+1, \beta+1)}(x)), which reduces the problem to evaluating a Jacobi polynomial of a lower degree with modified parameters.20

Recent advancements have led to the development of fast algorithms for multi-dimensional Jacobi polynomial transforms.5 These algorithms leverage the structure of the Jacobi differential equation and employ techniques such as the Hadamard product with a numerically low-rank matrix and multi-dimensional Fast Fourier Transforms (FFTs) to achieve near-optimal computational complexity, often around (O(n^d \log n)) or (O(n^d \log^2 n)) for a problem size (n) in (d) dimensions.26 These developments are particularly significant for applications involving high-dimensional data and spectral methods for solving partial differential equations.26

### 3.3 Density Properties

The sequence of Jacobi polynomials ({P_n^{(\alpha, \beta)}(x)}_{n \geq 0}) forms a complete orthogonal basis for the weighted Hilbert space (L^2([-1, 1], (1-x)^\alpha (1+x)^\beta)) for (\alpha, \beta > -1).4 This completeness implies that any function (f(x)) that is square-integrable with respect to the weight function over the interval ([-1, 1]) can be uniquely represented as a Jacobi-Fourier series:

f(x) = \sum_{n=0}^{\infty} a_n P_n^{(\alpha, \beta)}(x)

where the coefficients (a_n) can be determined using the orthogonality property.27 The density property ensures that such functions can be approximated arbitrarily closely by a finite linear combination of Jacobi polynomials, making them a powerful tool for function approximation.27

Jacobi polynomials exhibit strong approximation power for smooth functions, and their convergence properties are well-studied.27 They are frequently used in spectral methods for solving differential equations, where they can provide high accuracy, especially for problems with smooth solutions.26 The choice of parameters (\alpha) and (\beta) allows for tailoring the basis to match the behavior of the function being approximated, particularly near the endpoints of the interval ([-1, 1]).

### 3.4 Representation of Multiscale Phenomena in Mechanical Data

While Jacobi polynomials are primarily defined on a global interval ([-1, 1]) and are generally used for global approximations, their application to multiscale phenomena in mechanical data is not as direct as that of B-splines or wavelets, which inherently possess local or multiresolution structures.26 However, Jacobi polynomials and related orthogonal polynomials can be incorporated into frameworks designed for multiscale analysis.

In spectral methods, which often utilize Jacobi polynomials as basis functions, domain decomposition techniques can be employed to handle problems with localized features or varying scales of behavior.26 By dividing the problem domain into smaller subdomains and using Jacobi polynomial expansions within each subdomain, a form of localized representation can be achieved. The parameters or degree of the polynomials in each subdomain can be adapted to better capture the local characteristics of the solution, thus providing a way to address multiscale aspects.32

Furthermore, Jacobi polynomials have been used in conjunction with other methods for multiscale analysis in specific applications within mechanical engineering. For example, they have been employed in Fourier-polynomial expansions for stochastic multiscale fracture analysis of functionally graded materials.32 They have also found use in uncertainty analysis of mechanical properties of structures, where the geometry or material properties might lead to multiscale behavior.31 While not a direct multiscale basis on their own, Jacobi polynomials can be a valuable component in more complex numerical methods designed to handle multiscale problems in mechanics.

### 3.5 Strengths and Weaknesses of Jacobi Polynomials  

|   |   |   |
|---|---|---|
|Feature|Strengths|Weaknesses|
|Fast Computation|Efficient evaluation using recurrence relations. Fast algorithms for multi-dimensional transforms are being developed.||
|Density|Orthogonality simplifies coefficient determination. Completeness ensures good approximation for functions in the weighted Hilbert space. Basis for high-accuracy spectral methods.|Global support might be inefficient for highly localized multiscale features. Mapping complex mechanical data to ([-1, 1]) might require careful consideration.|
|Multiscale Rep.|Can be used in conjunction with domain decomposition or other multiscale methods. Applications in specific multiscale mechanical problems exist.|Primarily global basis functions; do not inherently possess local refinement or multiresolution structure.|

## 4. Wavelet Basis Functions

### 4.1 Mathematical Definition and Properties

Wavelets are mathematical functions that exhibit wave-like oscillations with an amplitude that begins at zero, increases or decreases, and then returns to zero one or more times, typically within a limited duration.33 They are often described as "brief oscillations" or "little waves" and stand in contrast to sinusoidal waves that extend infinitely. A wavelet basis is constructed from a single function called the mother wavelet (\psi(t)) through scaling (dilation) and shifting (translation).34 Often, a related scaling function (\phi(t)), also known as the father wavelet, is used in conjunction with the mother wavelet to form a complete basis.34

For a function (\psi(t)) to be considered a mother wavelet, it typically satisfies certain properties, including having zero mean ((\int_{-\infty}^{\infty} \psi(t) dt = 0)) and being square-integrable with unit energy ((\int_{-\infty}^{\infty} |\psi(t)|^2 dt = 1)).34 For the continuous wavelet transform, the mother wavelet must also satisfy an admissibility condition, which loosely relates to a form of half-differentiability ensuring a stable and invertible transform.34

A wavelet basis is generated by scaling the mother wavelet by a factor (a) and translating it by (b), resulting in the family of wavelets (\psi_{a,b}(t) = \frac{1}{\sqrt{a}} \psi(\frac{t-b}{a})).34 The scaling parameter (a) controls the width or frequency of the wavelet, while the translation parameter (b) determines its position in time or space.

The framework of Multiresolution Analysis (MRA) provides a structured way to construct wavelet bases.38 An MRA consists of a sequence of nested subspaces (V_j) of (L^2(\mathbb{R})) with different resolutions, satisfying properties like self-similarity in time and scale, regularity (generated by shifts of a scaling function), and completeness.40 The scaling function (\phi(t)) generates the basis for the space (V_0) at the coarsest level, and the mother wavelet (\psi(t)) generates the basis for the orthogonal complement (W_0) of (V_0) in (V_{-1}), capturing the details between consecutive resolutions.41 Scaling and translating (\psi(t)) then provide wavelet bases for the detail spaces at all resolutions.

There exists a wide variety of wavelet families, each with different properties and suited for various applications. These include orthogonal wavelets (e.g., Daubechies, Symlets, Haar), biorthogonal wavelets, continuous wavelets (e.g., Morlet, Mexican hat), discrete wavelets, and wavelet packets.33 An important property of wavelets is the number of vanishing moments. A wavelet with (M) vanishing moments is orthogonal to polynomials of degree less than (M), which is crucial for achieving sparse representations of smooth signals.39

### 4.2 Computational Efficiency

Wavelet analysis benefits significantly from the existence of the Fast Wavelet Transform (FWT) algorithm, which provides a highly efficient way to decompose a signal into its wavelet coefficients and reconstruct it.36 The FWT, often based on a filter bank approach derived from the scaling and wavelet functions, typically has a computational complexity of (O(N \log N)) for a signal of length (N), and in some optimized implementations, even (O(N)) complexity can be achieved.36 This efficiency makes wavelet analysis practical for processing large datasets and for real-time applications.

The FWT works by recursively applying low-pass (scaling filter) and high-pass (wavelet filter) filters to the signal at each scale, followed by downsampling.45 This process decomposes the signal into approximation coefficients at coarser scales and detail coefficients capturing the high-frequency information.47 The inverse FWT (IDWT) reconstructs the original signal from these coefficients by reversing the process, involving upsampling and convolution with synthesis filters.47

The computational efficiency of the FWT, stemming from its dyadic multiscale structure and the use of FIR filters, is a key reason why wavelets are so widely used in signal processing and related fields.47 This efficiency is particularly advantageous for KAN networks dealing with large amounts of mechanical data that might exhibit complex temporal or spatial variations.

### 4.3 Density Properties

Wavelets are renowned for their ability to provide sparse representations for signals that contain localized features, transients, or discontinuities.9 For signals that are smooth except for a few localized irregularities, the wavelet transform tends to produce many coefficients that are close to zero, with only a small number of significant coefficients corresponding to the locations of these irregularities.37 This sparsity is a direct consequence of the local support and vanishing moment properties of many wavelet families.37

In regions where the signal is smooth, the wavelet coefficients are typically small because the wavelets, having zero mean and vanishing moments, are nearly orthogonal to the local polynomial behavior of the signal.37 Conversely, at points where the signal changes rapidly, the wavelet coefficients tend to be large, indicating the presence of high-frequency components or sharp transitions.

The sparse representation offered by wavelets is highly valuable for data compression, denoising, and feature extraction.35 By applying thresholding to the wavelet coefficients, small, noise-like coefficients can be discarded, leading to a compressed representation of the signal that retains its essential features.35 For KAN networks, this sparsity can translate to more efficient models with fewer effective parameters, potentially improving generalization and reducing computational demands, especially when dealing with mechanical data that might contain localized events or sharp gradients.

### 4.4 Representation of Multiscale Phenomena

The inherent multiresolution structure of wavelet analysis makes it exceptionally well-suited for representing multiscale phenomena in mechanical data.33 The decomposition of a signal into different scale components or frequency bands allows for the analysis of phenomena occurring at various levels of detail simultaneously.33

Wavelets can be used for a wide range of multiscale analyses, including feature detection at different scales, denoising by separating signal components from noise based on their frequency characteristics, and compression by exploiting the sparsity of the wavelet representation.34 In mechanical engineering, wavelets have found applications in analyzing vibrations, detecting faults in machinery by identifying transient signatures at specific scales, and processing signals with complex frequency content that might arise from systems exhibiting multiscale behavior.36

The connection between B-splines and wavelets, particularly the development of B-spline wavelets for multiscale shape representation, further underscores the utility of wavelet-based approaches in handling geometric and physical data with features at multiple scales.15 The ability of wavelets to provide both time (or spatial) and frequency localization makes them a powerful tool for analyzing and representing mechanical data where phenomena are localized in both domain and scale. KAN networks can potentially leverage this multiscale representation to learn complex relationships in mechanical systems that manifest across different scales, leading to more accurate and robust models.

### 4.5 Strengths and Weaknesses of Wavelets

|   |   |   |
|---|---|---|
|Feature|Strengths|Weaknesses|
|Fast Computation|Efficient Fast Wavelet Transform (FWT) algorithm for decomposition and reconstruction.|Choosing the appropriate wavelet family and decomposition level can be application-dependent and non-trivial.|
|Density|Ability to provide sparse representations for signals with localized features, transients, and discontinuities. Effective for data compression through thresholding.|Might not be as smooth as polynomial bases for representing purely smooth functions.|
|Multiscale Rep.|Inherent multiresolution structure allows for decomposition into different scale components. Effective for multiscale analysis, feature detection, and denoising. Applications in vibration analysis and fault detection in mechanical systems.|Boundary effects can arise when dealing with finite-length data.|

## 5. Gaussian Radial Basis Functions (RBFs)

### 5.1 Mathematical Definition and Properties

A Radial Basis Function (RBF) is a real-valued function whose value depends only on the distance between the input vector (\mathbf{x}) and a fixed point (\mathbf{c}), known as the center.52 Mathematically, this is expressed as (\phi(\mathbf{x}) = \phi(|\mathbf{x} - \mathbf{c}|)), where (|\cdot|) denotes a distance metric, typically the Euclidean distance. The Gaussian RBF is a specific type of RBF defined as:

\phi(r) = e^{-(\epsilon r)^2}

where (r = |\mathbf{x} - \mathbf{c}|) is the radial distance, and (\epsilon) is a shape parameter that controls the width of the Gaussian function.52 A smaller value of (\epsilon) results in a wider Gaussian, while a larger value leads to a narrower, more peaked function.

Gaussian RBFs possess several key properties. They exhibit radial symmetry, meaning their value is constant for all points at a given distance from the center.53 They are infinitely smooth, belonging to the class of (C^\infty) functions, which implies they are differentiable to any order.53 Gaussian RBFs are also strictly positive definite, a property important in interpolation as it ensures the existence and uniqueness of the interpolant.53 While they have non-compact support, meaning they are non-zero for all finite values of (r), they decay rapidly as the distance from the center increases, effectively having a localized influence.53

Other common types of RBFs include Multiquadric ((\phi(r) = \sqrt{1 + (\epsilon r)^2})), Inverse Multiquadric ((\phi(r) = 1/\sqrt{1 + (\epsilon r)^2})), and Thin Plate Spline ((\phi(r) = r^2 \log(r))).53 Gaussian RBFs are widely used as kernels in Support Vector Machines, as activation functions in Radial Basis Function Networks, and in various interpolation and approximation tasks.53

### 5.2 Computational Efficiency

The computational cost of evaluating a function approximated by a sum of Gaussian RBFs depends on the number of centers (N) and the dimensionality of the input data (d). If a function (y(\mathbf{x})) is represented as (y(\mathbf{x}) = \sum_{i=1}^{N} w_i \phi(|\mathbf{x} - \mathbf{c}_i|)), then for each input (\mathbf{x}), we need to compute the distance to each of the (N) centers (\mathbf{c}_i), evaluate the Gaussian function, and then perform a weighted sum.53 If the number of centers (N) is large, this evaluation process can become computationally expensive, especially in high-dimensional spaces.

A significant challenge with RBFs, particularly when using a large number of centers and small shape parameters (flat Gaussians), is the potential for ill-conditioning of the interpolation matrix in methods like RBF-Direct.56 Ill-conditioning can lead to numerical instability and inaccurate results. While stable methods like RBF-QR have been developed to overcome this issue, they often come with a higher computational cost, such as (O(N^3)) complexity with respect to the number of centers.56

To mitigate the computational cost associated with a large number of centers, various acceleration techniques have been proposed, such as using tree-based data structures (e.g., kd-trees) for efficient nearest neighbor searches or employing fast multipole methods to approximate the summation.58 However, these techniques often involve a trade-off between speed and memory usage. For KAN networks, the computational efficiency of the chosen RBF kernel and the number of centers used will be critical factors in the overall performance of the network.56

### 5.3 Density Properties

Gaussian RBFs possess the property of universal approximation, meaning that a function approximated by a sufficiently large number of Gaussian RBFs with appropriately chosen centers and shape parameters can achieve arbitrary accuracy for any continuous function on a compact domain.52 This powerful property makes them a versatile tool for modeling complex relationships in data.

The effectiveness of function approximation using Gaussian RBFs heavily depends on the placement of the RBF centers and the selection of the shape parameter (\epsilon).52 The centers should ideally be distributed in a way that covers the input space adequately, and the shape parameter needs to be chosen to balance between the smoothness of the approximation and its fidelity to the data. Often, a smaller shape parameter (flatter Gaussians) can lead to better accuracy, but as mentioned earlier, this can also exacerbate ill-conditioning issues.56

Gaussian RBFs are widely used for interpolation of scattered data, where the goal is to find a smooth function that passes through a given set of data points.52 They are also employed in surface reconstruction from point clouds, where they can create continuous and smooth surfaces that fit the data.60 The universal approximation capability of Gaussian RBFs makes them a strong candidate for modeling the complex and potentially nonlinear relationships present in mechanical data within KAN networks.52

### 5.4 Representation of Multiscale Phenomena in Mechanical Data

While standard Gaussian RBFs might not inherently have a multiresolution structure, extensions like hierarchical RBF networks (HRBFNs) and multiscale Gaussian RBFs have been developed to address phenomena occurring at different scales.61 HRBFNs typically consist of multiple layers, each with Gaussian RBFs operating at a different scale, allowing the network to capture both coarse and fine details of the data.62 Multiscale Gaussian RBFs can also involve using multiple kernel widths (shape parameters) for each center, enabling the representation of features at various scales around the same spatial location.61

Gaussian RBFs have also found applications in representing complex spatial data relevant to mechanics, such as 3D geometry and radiance fields.58 These applications often involve using a large number of RBF centers to capture intricate details, and the development of efficient training and evaluation methods is an active area of research.58 The ability of RBFs to model complex shapes and fields with high accuracy, coupled with multiscale extensions, suggests their potential for representing mechanical data where features of interest exist at varying scales, such as in simulations requiring different levels of resolution in different regions.62

### 5.5 Strengths and Weaknesses of Gaussian RBFs

|   |   |   |
|---|---|---|
|Feature|Strengths|Weaknesses|
|Fast Computation||Evaluation can be computationally expensive with a large number of centers. Potential for ill-conditioning, especially with flat Gaussians. Non-compact support might be inefficient for highly localized phenomena.|
|Density|Universal approximation capability allows for modeling complex relationships. Infinite smoothness leads to smooth approximations. Well-suited for interpolation and surface reconstruction.|Performance highly dependent on the choice and placement of centers and the shape parameter.|
|Multiscale Rep.|Multiscale extensions like HRBFNs and multiscale Gaussian RBFs enable representation of phenomena at different scales. Applications in representing 3D geometry and radiance fields.|Standard Gaussian RBFs do not inherently possess a multiresolution structure.|

## 6. Comparative Analysis and Discussion

The choice of basis function for KAN networks dealing with mechanical data hinges on the specific requirements of the application, including the nature of the data, the desired accuracy, computational constraints, and the importance of representing multiscale phenomena.

B-splines stand out for their local support, which leads to computational efficiency and localized control. Their ability to handle varying degrees of smoothness and their well-established use in CAD and FEM make them suitable for representing complex mechanical geometries, especially when local refinement is needed for multiscale features. However, managing knot vectors can be complex, and boundary conditions might require special attention.

Jacobi polynomials offer strong approximation properties and are the basis for high-accuracy spectral methods. Their global nature might limit their efficiency for highly localized multiscale features, but they can be valuable when the overall behavior is smooth and can be mapped to the interval ([-1, 1]). Recent advances in fast algorithms are improving their computational efficiency for higher-dimensional problems.

Wavelets excel at representing multiscale phenomena due to their inherent multiresolution structure. The Fast Wavelet Transform provides computational efficiency, and their ability to offer sparse representations for signals with localized features is highly advantageous for mechanical data that might contain transients or singularities. Choosing the right wavelet family and handling boundaries can be challenging.

Gaussian RBFs offer universal approximation and are well-suited for interpolation and surface reconstruction. Their computational cost can be high, especially with a large number of centers, and they can suffer from ill-conditioning. However, multiscale extensions are being developed, and their ability to model complex, nonlinear relationships makes them a powerful option, particularly for high-dimensional data.

The following table summarizes the key strengths and weaknesses across the criteria:

|   |   |   |   |
|---|---|---|---|
|Basis Function|Fast Computation|Density|Multiscale Representation|
|B-splines|Efficient evaluation (local support). Efficient differentiation.|Good approximation with few parameters. Local knot refinement for density control.|Local refinement (knot insertion). Hierarchical B-splines. Well-established in geometric modeling and FEM.|
|Jacobi Basis|Efficient evaluation via recurrence. Fast multi-dimensional transforms emerging.|Strong approximation for smooth functions. Orthogonal basis. Basis for spectral methods.|Primarily global; requires domain decomposition or other methods for multiscale. Applications in specific multiscale mechanical problems.|
|Wavelets|Very efficient Fast Wavelet Transform (FWT).|Sparse representation for localized features and transients.|Inherent multiresolution structure. Effective for multiscale analysis, feature detection, and denoising.|
|Gaussian RBFs|Costly evaluation with many centers. Potential ill-conditioning. Acceleration techniques exist.|Universal approximation capability. Smooth approximations. Good for interpolation.|Multiscale extensions (HRBFNs, multiscale RBFs) are being developed. Applications in representing complex 3D geometry.|

For KAN networks dealing with smooth mechanical geometries where global behavior is dominant, Jacobi polynomials might be a good choice, especially if the data can be naturally mapped to ([-1, 1]). If the data involves complex shapes with varying levels of detail and requires localized control, B-splines could be more suitable. For mechanical data characterized by transients, singularities, or phenomena occurring across multiple frequency bands or scales, wavelets would likely be the most effective. Finally, if the focus is on modeling highly nonlinear relationships in potentially high-dimensional mechanical data, and computational resources allow, Gaussian RBFs, possibly in a hierarchical or multiscale configuration, could be considered.

## 7. Conclusion

This report has provided a detailed analysis of B-splines, Jacobi basis, wavelets, and Gaussian RBFs, highlighting their mathematical definitions, properties, computational efficiency, density characteristics, and their suitability for representing multiscale phenomena, particularly in the context of mechanical data for KAN networks. Each basis function type offers a unique set of strengths and weaknesses that make it more or less appropriate for specific applications. The selection of the optimal basis function for a KAN network ultimately depends on a careful consideration of the problem at hand, the nature of the data being modeled, and the desired trade-offs between computational cost, approximation accuracy, and the ability to capture the multiscale features inherent in many mechanical systems.

#### Sources des citations

1. en.wikipedia.org, consulté le avril 1, 2025, [https://en.wikipedia.org/wiki/B-spline#:~:text=In%20numerical%20analysis%2C%20a%20B,spline%20functions%20of%20that%20degree.](https://en.wikipedia.org/wiki/B-spline#:~:text=In%20numerical%20analysis%2C%20a%20B,spline%20functions%20of%20that%20degree.)
    
2. B-spline - Wikipedia, consulté le avril 1, 2025, [https://en.wikipedia.org/wiki/B-spline](https://en.wikipedia.org/wiki/B-spline)
    
3. B-spline Basis Functions: Definition, consulté le avril 1, 2025, [https://pages.mtu.edu/~shene/COURSES/cs3621/NOTES/spline/B-spline/bspline-basis.html](https://pages.mtu.edu/~shene/COURSES/cs3621/NOTES/spline/B-spline/bspline-basis.html)
    
4. www.stat.cmu.edu, consulté le avril 1, 2025, [https://www.stat.cmu.edu/~brian/valerie/617-2022/617-2021/0%20-%20nonparametric%20methods/splines/Matrix%20Method...%20(Ismail,%20IEEE).pdf](https://www.stat.cmu.edu/~brian/valerie/617-2022/617-2021/0%20-%20nonparametric%20methods/splines/Matrix%20Method...%20\(Ismail,%20IEEE\).pdf)
    
5. B-spline Basis Functions: Important Properties, consulté le avril 1, 2025, [https://pages.mtu.edu/~shene/COURSES/cs3621/NOTES/spline/bspline-property.html](https://pages.mtu.edu/~shene/COURSES/cs3621/NOTES/spline/bspline-property.html)
    
6. Parametric Models of Function - Florent Brunet, consulté le avril 1, 2025, [https://www.brnt.eu/phd/node11.html](https://www.brnt.eu/phd/node11.html)
    
7. 1.4.2 B-spline curve - MIT, consulté le avril 1, 2025, [https://web.mit.edu/hyperbook/Patrikalakis-Maekawa-Cho/node17.html](https://web.mit.edu/hyperbook/Patrikalakis-Maekawa-Cho/node17.html)
    
8. Efficient Derivative Computation for Cumulative B-Splines on Lie Groups, consulté le avril 1, 2025, [https://cvg.cit.tum.de/_media/spezial/bib/sommer19spline.pdf](https://cvg.cit.tum.de/_media/spezial/bib/sommer19spline.pdf)
    
9. In computational dealings with splines, the question of representation is of primary importance. For splines of fixed order on a - Stanford University, consulté le avril 1, 2025, [https://web.stanford.edu/class/cme324/classics/deboor.pdf](https://web.stanford.edu/class/cme324/classics/deboor.pdf)
    
10. Adaptive Nonparametric Density Estimation with B-Spline Bases, consulté le avril 1, 2025, [https://www.mdpi.com/2227-7390/11/2/291](https://www.mdpi.com/2227-7390/11/2/291)
    
11. Chapter 2 B-Splines - Rice Statistics, consulté le avril 1, 2025, [https://www.stat.rice.edu/stat/RIMS2/Ch.2.pdf](https://www.stat.rice.edu/stat/RIMS2/Ch.2.pdf)
    
12. Finite Element Methods with B-Splines | SIAM Publications Library, consulté le avril 1, 2025, [https://epubs.siam.org/doi/book/10.1137/1.9780898717532](https://epubs.siam.org/doi/book/10.1137/1.9780898717532)
    
13. Finite Element Methods with B-Splines | SIAM Publications Library, consulté le avril 1, 2025, [https://epubs.siam.org/doi/10.1137/1.9780898717532](https://epubs.siam.org/doi/10.1137/1.9780898717532)
    
14. B-spline grid refinement in the multi-scale approach. - ResearchGate, consulté le avril 1, 2025, [https://www.researchgate.net/figure/B-spline-grid-refinement-in-the-multi-scale-approach_fig1_260432409](https://www.researchgate.net/figure/B-spline-grid-refinement-in-the-multi-scale-approach_fig1_260432409)
    
15. Multiscale curvature-based shape representation using B-spline ..., consulté le avril 1, 2025, [https://pubmed.ncbi.nlm.nih.gov/18267433/](https://pubmed.ncbi.nlm.nih.gov/18267433/)
    
16. Multiscale NURBS curves on the sphere and ellipsoid - University of Calgary, consulté le avril 1, 2025, [https://giv.cpsc.ucalgary.ca/pdf/MultiscaleNURBS.pdf](https://giv.cpsc.ucalgary.ca/pdf/MultiscaleNURBS.pdf)
    
17. Jacobi Polynomials and Some Related Functions - Mariana Marčoková and Vladimír Guldan - ResearchGate, consulté le avril 1, 2025, [https://www.researchgate.net/profile/M-Marcokova/publication/294287596_Jacobi_Polynomials_and_Some_Related_Functions/links/5d4e911da6fdcc370a89e153/Jacobi-Polynomials-and-Some-Related-Functions.pdf](https://www.researchgate.net/profile/M-Marcokova/publication/294287596_Jacobi_Polynomials_and_Some_Related_Functions/links/5d4e911da6fdcc370a89e153/Jacobi-Polynomials-and-Some-Related-Functions.pdf)
    
18. Jacobi polynomials - Wikipedia, consulté le avril 1, 2025, [https://en.wikipedia.org/wiki/Jacobi_polynomials](https://en.wikipedia.org/wiki/Jacobi_polynomials)
    
19. Jacobi Polynomial -- from Wolfram MathWorld, consulté le avril 1, 2025, [https://mathworld.wolfram.com/JacobiPolynomial.html](https://mathworld.wolfram.com/JacobiPolynomial.html)
    
20. 3.2 Jacobi Polynomials 3.2.1 Basic Properties - LSEC, consulté le avril 1, 2025, [https://lsec.cc.ac.cn/~hyu/teaching/shonm2013/STWchap3.2p.pdf](https://lsec.cc.ac.cn/~hyu/teaching/shonm2013/STWchap3.2p.pdf)
    
21. Jacobi Polynomials via Pictures - Penn Math, consulté le avril 1, 2025, [https://www2.math.upenn.edu/~yeya/pizza_2020-09-11.pdf](https://www2.math.upenn.edu/~yeya/pizza_2020-09-11.pdf)
    
22. (PDF) A Review on the Properties of Jacobi Polynomials. - ResearchGate, consulté le avril 1, 2025, [https://www.researchgate.net/publication/380040485_A_Review_on_the_Properties_of_Jacobi_Polynomials](https://www.researchgate.net/publication/380040485_A_Review_on_the_Properties_of_Jacobi_Polynomials)
    
23. A Computational Method Based on Shifted Jacobi Polynomials for the Fractional Differential Equations - ResearchGate, consulté le avril 1, 2025, [https://www.researchgate.net/publication/389806873_A_Computational_Method_Based_on_Shifted_Jacobi_Polynomials_for_the_Fractional_Differential_Equations](https://www.researchgate.net/publication/389806873_A_Computational_Method_Based_on_Shifted_Jacobi_Polynomials_for_the_Fractional_Differential_Equations)
    
24. Computing Derivatives of Jacobi Polynomials Using Bernstein Transformation and Differentiation Matrix - ResearchGate, consulté le avril 1, 2025, [https://www.researchgate.net/publication/233285592_Computing_Derivatives_of_Jacobi_Polynomials_Using_Bernstein_Transformation_and_Differentiation_Matrix](https://www.researchgate.net/publication/233285592_Computing_Derivatives_of_Jacobi_Polynomials_Using_Bernstein_Transformation_and_Differentiation_Matrix)
    
25. Computing Derivatives of Jacobi Polynomials Using Bernstein Transformation and Differentiation Matrix - Taylor & Francis Online, consulté le avril 1, 2025, [https://www.tandfonline.com/doi/pdf/10.1080/01630560802099761](https://www.tandfonline.com/doi/pdf/10.1080/01630560802099761)
    
26. Fast Algorithms for the Multi-dimensional Jacobi Polynomial Transform - arXiv, consulté le avril 1, 2025, [https://arxiv.org/pdf/1901.07275](https://arxiv.org/pdf/1901.07275)
    
27. arxiv.org, consulté le avril 1, 2025, [https://arxiv.org/pdf/2410.01009](https://arxiv.org/pdf/2410.01009)
    
28. (PDF) On the Approximation of the Jacobi Polynomials - ResearchGate, consulté le avril 1, 2025, [https://www.researchgate.net/publication/38371023_On_the_Approximation_of_the_Jacobi_Polynomials](https://www.researchgate.net/publication/38371023_On_the_Approximation_of_the_Jacobi_Polynomials)
    
29. Jacobi Collocation Method for Numerical Solutions of the Fractional Convection-Diffusion Equations with Variable Coefficients - ResearchGate, consulté le avril 1, 2025, [https://www.researchgate.net/publication/388958157_Jacobi_Collocation_Method_for_Numerical_Solutions_of_the_Fractional_Convection-Diffusion_Equations_with_Variable_Coefficients/download](https://www.researchgate.net/publication/388958157_Jacobi_Collocation_Method_for_Numerical_Solutions_of_the_Fractional_Convection-Diffusion_Equations_with_Variable_Coefficients/download)
    
30. Engineering Applications of Polynomial Matrix Method: A Review - ResearchGate, consulté le avril 1, 2025, [https://www.researchgate.net/publication/373104544_Engineering_Applications_of_Polynomial_Matrix_Method_A_Review](https://www.researchgate.net/publication/373104544_Engineering_Applications_of_Polynomial_Matrix_Method_A_Review)
    
31. An Efficient Orthogonal Polynomial Method for Auxetic Structure Analysis with Epistemic Uncertainties - MDPI, consulté le avril 1, 2025, [https://www.mdpi.com/2297-8747/27/3/49](https://www.mdpi.com/2297-8747/27/3/49)
    
32. Stochastic multiscale fracture analysis of three-dimensional functionally graded composites - User pages, consulté le avril 1, 2025, [https://user.engineering.uiowa.edu/~rahman/efm_multiscale3D.pdf](https://user.engineering.uiowa.edu/~rahman/efm_multiscale3D.pdf)
    
33. en.wikipedia.org, consulté le avril 1, 2025, [https://en.wikipedia.org/wiki/Wavelet#:~:text=A%20wavelet%20is%20a%20mathematical,resolution%20that%20matches%20its%20scale.](https://en.wikipedia.org/wiki/Wavelet#:~:text=A%20wavelet%20is%20a%20mathematical,resolution%20that%20matches%20its%20scale.)
    
34. Wavelet - Wikipedia, consulté le avril 1, 2025, [https://en.wikipedia.org/wiki/Wavelet](https://en.wikipedia.org/wiki/Wavelet)
    
35. Intro. to Signal Processing:Wavelets and wavelet denoising - TerpConnect/Glue account, consulté le avril 1, 2025, [https://terpconnect.umd.edu/~toh/spectrum/wavelets.html](https://terpconnect.umd.edu/~toh/spectrum/wavelets.html)
    
36. Fast wavelet transform – Knowledge and References - Taylor & Francis, consulté le avril 1, 2025, [https://taylorandfrancis.com/knowledge/Engineering_and_technology/Industrial_engineering_%26_manufacturing/Fast_wavelet_transform/](https://taylorandfrancis.com/knowledge/Engineering_and_technology/Industrial_engineering_%26_manufacturing/Fast_wavelet_transform/)
    
37. Sparse Representations - A Wavelet Tour of Signal Processing, consulté le avril 1, 2025, [https://wavelet-tour.github.io/files/05-Ch01-P374370.pdf](https://wavelet-tour.github.io/files/05-Ch01-P374370.pdf)
    
38. AN OVERVIEW OF WAVELET BASED MULTIRESOLUTION ANALYSES Contents. - GitHub Pages, consulté le avril 1, 2025, [https://cm-bell-labs.github.io/who/wim/papers/overview.pdf](https://cm-bell-labs.github.io/who/wim/papers/overview.pdf)
    
39. Wavelet theory demystified - Biomedical Imaging Group, consulté le avril 1, 2025, [https://bigwww.epfl.ch/preprints/unser0302p.pdf](https://bigwww.epfl.ch/preprints/unser0302p.pdf)
    
40. Wavelet Bases, consulté le avril 1, 2025, [https://www.di.ens.fr/~mallat/College/WaveletTourChap7.pdf](https://www.di.ens.fr/~mallat/College/WaveletTourChap7.pdf)
    
41. Multiresolution analysis - Wikipedia, consulté le avril 1, 2025, [https://en.wikipedia.org/wiki/Multiresolution_analysis](https://en.wikipedia.org/wiki/Multiresolution_analysis)
    
42. Choose a Wavelet - MathWorks, consulté le avril 1, 2025, [https://www.mathworks.com/help/wavelet/gs/choose-a-wavelet.html](https://www.mathworks.com/help/wavelet/gs/choose-a-wavelet.html)
    
43. Wavelet Families - MathWorks, consulté le avril 1, 2025, [https://www.mathworks.com/help/wavelet/ug/wavelet-families-additional-discussion.html](https://www.mathworks.com/help/wavelet/ug/wavelet-families-additional-discussion.html)
    
44. ICES REPORT 18-22 Multi-degree B-splines: Algorithmic computation and properties - Oden Institute, consulté le avril 1, 2025, [https://www.oden.utexas.edu/media/reports/2018/1822.pdf](https://www.oden.utexas.edu/media/reports/2018/1822.pdf)
    
45. Fast Wavelet Transform | PDF | Wavelet | Functional Analysis - Scribd, consulté le avril 1, 2025, [https://www.scribd.com/document/661992353/Fast-wavelet-transform](https://www.scribd.com/document/661992353/Fast-wavelet-transform)
    
46. Spherical Wavelets: Efficiently Representing Functions on the Sphere - Caltech Multi-Res Modeling Group, consulté le avril 1, 2025, [https://multires.caltech.edu/pubs/sphwave.pdf](https://multires.caltech.edu/pubs/sphwave.pdf)
    
47. Fast Wavelet Transform (FWT) Algorithm - MathWorks, consulté le avril 1, 2025, [https://www.mathworks.com/help/wavelet/ug/fast-wavelet-transform-fwt-algorithm.html](https://www.mathworks.com/help/wavelet/ug/fast-wavelet-transform-fwt-algorithm.html)
    
48. Hyper-sparsity of the density matrix in a wavelet representation - NASA ADS, consulté le avril 1, 2025, [https://ui.adsabs.harvard.edu/abs/arXiv:cond-mat%2F9806069](https://ui.adsabs.harvard.edu/abs/arXiv:cond-mat%2F9806069)
    
49. Wavelet Scattering - MathWorks, consulté le avril 1, 2025, [https://www.mathworks.com/help/wavelet/ug/wavelet-scattering.html](https://www.mathworks.com/help/wavelet/ug/wavelet-scattering.html)
    
50. Wavelets and multiscale phenomena in computational combustion | Request PDF, consulté le avril 1, 2025, [https://www.researchgate.net/publication/226897788_Wavelets_and_multiscale_phenomena_in_computational_combustion](https://www.researchgate.net/publication/226897788_Wavelets_and_multiscale_phenomena_in_computational_combustion)
    
51. Wavelets and Multiresolution Analysis - YouTube, consulté le avril 1, 2025, [https://www.youtube.com/watch?v=y7KLbd7n75g](https://www.youtube.com/watch?v=y7KLbd7n75g)
    
52. Radial Basis Function Interpolation | by Natsnoyuki AI Lab - Medium, consulté le avril 1, 2025, [https://medium.com/@natsunoyuki/radial-basis-function-interpolation-e1152476758e](https://medium.com/@natsunoyuki/radial-basis-function-interpolation-e1152476758e)
    
53. Radial basis function - Wikipedia, consulté le avril 1, 2025, [https://en.wikipedia.org/wiki/Radial_basis_function](https://en.wikipedia.org/wiki/Radial_basis_function)
    
54. Radial Basis Functions Definition | DeepAI, consulté le avril 1, 2025, [https://deepai.org/machine-learning-glossary-and-terms/radial-basis-function](https://deepai.org/machine-learning-glossary-and-terms/radial-basis-function)
    
55. Machine Learning Application of Generalized Gaussian Radial Basis Function and Its Reproducing Kernel Theory - MDPI, consulté le avril 1, 2025, [https://www.mdpi.com/2227-7390/12/6/829](https://www.mdpi.com/2227-7390/12/6/829)
    
56. stable computations with gaussian radial basis functions - University of Colorado Boulder, consulté le avril 1, 2025, [https://www.colorado.edu/amath/sites/default/files/attached-files/siscmanuscript.pdf](https://www.colorado.edu/amath/sites/default/files/attached-files/siscmanuscript.pdf)
    
57. (PDF) Stable Computations with Gaussian Radial Basis Functions, consulté le avril 1, 2025, [https://www.researchgate.net/publication/220411597_Stable_Computations_with_Gaussian_Radial_Basis_Functions](https://www.researchgate.net/publication/220411597_Stable_Computations_with_Gaussian_Radial_Basis_Functions)
    
58. Gaussian Radial Basis Functions for Fast and Accurate Representation and Reconstruction of Neural Fields - arXiv, consulté le avril 1, 2025, [https://arxiv.org/html/2503.06762v1](https://arxiv.org/html/2503.06762v1)
    
59. Review Article Using Radial Basis Function Networks for Function Approximation and Classification - NC State ISE, consulté le avril 1, 2025, [https://ise.ncsu.edu/wp-content/uploads/sites/9/2022/01/Using-RBF-for-Function-Approximation-and-Classfication.pdf](https://ise.ncsu.edu/wp-content/uploads/sites/9/2022/01/Using-RBF-for-Function-Approximation-and-Classfication.pdf)
    
60. Reconstruction and Representation of 3D Objects with Radial Basis Functions, consulté le avril 1, 2025, [https://www.cs.jhu.edu/~misha/Fall05/Papers/carr01.pdf](https://www.cs.jhu.edu/~misha/Fall05/Papers/carr01.pdf)
    
61. (PDF) Generalized multiscale radial basis function networks - ResearchGate, consulté le avril 1, 2025, [https://www.researchgate.net/publication/5854064_Generalized_multiscale_radial_basis_function_networks](https://www.researchgate.net/publication/5854064_Generalized_multiscale_radial_basis_function_networks)
    
62. (PDF) Multiscale approximation with hierarchical radial basis ..., consulté le avril 1, 2025, [https://www.researchgate.net/publication/3303343_Multiscale_approximation_with_hierarchical_radial_basis_functions_networks](https://www.researchgate.net/publication/3303343_Multiscale_approximation_with_hierarchical_radial_basis_functions_networks)
    
63. [Literature Review] Gaussian RBFNet: Gaussian Radial Basis Functions for Fast and Accurate Representation and Reconstruction of Neural Fields - Moonlight, consulté le avril 1, 2025, [https://www.themoonlight.io/review/gaussian-rbfnet-gaussian-radial-basis-functions-for-fast-and-accurate-representation-and-reconstruction-of-neural-fields](https://www.themoonlight.io/review/gaussian-rbfnet-gaussian-radial-basis-functions-for-fast-and-accurate-representation-and-reconstruction-of-neural-fields)