
- Abstract class for all packings (likely just sphere packing)
# Sphere packing

- Homogeneous packing, probability distribution over radii
- No contact between spheres or with boundary
- RSA algorithm : try random sphere placements until one fits
- Optimization : batch placements
	- KDtree, multiprocessing : useless for small amounts (fast without), useless for big amounts (I don't have an HPC implementation, see Marc Josien RSA implementation)
- Tried implement relaxation : completely useless
- It is the right size distribution !! for uniform, well obviously slightly biased towards smaller spheres if big packing



## VTK exporter

- Complicated, specific to Amitex
- Did it though thanks to the website

