import numpy as np
import matplotlib.pyplot as plt
import open3d as o3d
import pygmsh
import gmsh
import meshio
import random
from scipy.stats import lognorm

class SpherePacking:
    def __init__(self, domain_size=[1.0, 1.0, 1.0], is_3d=True):
        """
        Initialize sphere packing generator
        
        Parameters:
        -----------
        domain_size : tuple
            Size of the domain in each dimension (x, y, z) or (x, y) for 2D
        is_3d : bool
            True for 3D sphere packing, False for 2D disk packing
        """
        self.is_3d = is_3d
        if is_3d:
            self.domain_size = domain_size
        else:
            self.domain_size = domain_size[:2]
        self.centers = None
        self.radii = None
        self.porosity = None
    
    def generate_monodisperse(self, radius, target_porosity=0.4, max_attempts=10000):
        """
        Generate monodisperse sphere packing with specified radius and porosity
        
        Parameters:
        -----------
        radius : float
            Radius of all spheres
        target_porosity : float
            Target porosity (void fraction) between 0 and 1
        max_attempts : int
            Maximum placement attempts before giving up
        
        Returns:
        --------
        centers : numpy.ndarray
            Array of sphere center coordinates
        radii : numpy.ndarray
            Array of sphere radii
        """
        # Calculate target number of spheres based on porosity
        dim = 3 if self.is_3d else 2  # Ensure correct dimensionality
        domain_volume = np.prod(self.domain_size[:dim])
        sphere_volume = (4/3) * np.pi * radius**3 if self.is_3d else np.pi * radius**2
        target_num_spheres = int((domain_volume * target_porosity) / sphere_volume)

        centers = []
        attempts = 0
        voxel_grid_size = 2 * radius
        grid_shape = np.ceil(np.array(self.domain_size[:dim]) / voxel_grid_size).astype(int)
        voxel_grid = {}

        neighbor_offsets = np.array(
            [[dx, dy, dz] for dx in [-1, 0, 1] for dy in [-1, 0, 1] for dz in ([-1, 0, 1] if self.is_3d else [0])]
        )  # Offsets for checking neighboring voxels

        while len(centers) < target_num_spheres and attempts < max_attempts:
            new_center = np.array([
                random.uniform(radius, self.domain_size[i] - radius) for i in range(dim)
            ])  # Generate in correct dimensionality

            grid_key = tuple((new_center // voxel_grid_size).astype(int))
            overlap = False

            # Check not only the current voxel but also its neighbors
            for offset in neighbor_offsets:
                neighbor_key = tuple(np.array(grid_key) + offset[:dim])  # Use only relevant dimensions
                if neighbor_key in voxel_grid:
                    for neighbor in voxel_grid[neighbor_key]:
                        if np.linalg.norm(new_center - neighbor) < 2 * radius * (1 - 1e-6):
                            overlap = True
                            break
                if overlap:
                    break  # Stop checking further if an overlap is found

            if not overlap:
                centers.append(new_center)
                if grid_key not in voxel_grid:
                    voxel_grid[grid_key] = []
                voxel_grid[grid_key].append(new_center)

            attempts += 1

        self.centers = np.array(centers)
        self.radii = np.ones(len(centers)) * radius
        total_sphere_volume = len(centers) * sphere_volume
        self.porosity = total_sphere_volume / domain_volume

        print(f"Generated {len(centers)} spheres with porosity {self.porosity:.4f}")
        return self.centers, self.radii
    
    def generate_polydisperse(self, size_distribution, target_porosity=0.4, max_attempts=1000):
        """
        Generate polydisperse sphere packing with specified size distribution and porosity
        
        Parameters:
        -----------
        size_distribution : dict
            Dictionary specifying the size distribution parameters:
            - 'type': 'lognormal', 'uniform', or 'custom'
            - Additional parameters depending on type
        target_porosity : float
            Target porosity (void fraction) between 0 and 1
        max_attempts : int
            Maximum placement attempts before giving up
            
        Returns:
        --------
        centers : numpy.ndarray
            Array of sphere center coordinates
        radii : numpy.ndarray
            Array of sphere radii
        """
        # Initialize
        centers = []
        radii = []
        domain_volume = np.prod(self.domain_size) if self.is_3d else (self.domain_size[0] * self.domain_size[1])
        total_volume = 0
        target_solid_volume = domain_volume * target_porosity
        
        # Generate radius distribution
        dist_type = size_distribution.get('type', 'lognormal')
        
        if dist_type == 'lognormal':
            mean = size_distribution.get('mean', 0.1)
            sigma = size_distribution.get('sigma', 0.5)
            min_r = size_distribution.get('min_radius', mean/3)
            max_r = size_distribution.get('max_radius', mean*3)
            
            # Pre-generate more radii than needed
            num_estimate = int(target_solid_volume / ((4/3) * np.pi * mean**3)) * 2 if self.is_3d else \
                           int(target_solid_volume / (np.pi * mean**2)) * 2
            
            # Generate from lognormal distribution
            s = sigma  # shape parameter
            scale = np.exp(np.log(mean) - s**2/2)  # scale parameter to get desired mean
            candidate_radii = lognorm.rvs(s=s, scale=scale, size=num_estimate)
            
            # Filter by min/max constraints
            candidate_radii = candidate_radii[(candidate_radii >= min_r) & (candidate_radii <= max_r)]
            
        elif dist_type == 'uniform':
            min_r = size_distribution.get('min_radius', 0.05)
            max_r = size_distribution.get('max_radius', 0.15)
            
            # Pre-generate more radii than needed
            num_estimate = int(target_solid_volume / ((4/3) * np.pi * ((min_r + max_r)/2)**3)) * 2 if self.is_3d else \
                           int(target_solid_volume / (np.pi * ((min_r + max_r)/2)**2)) * 2
            
            candidate_radii = np.random.uniform(min_r, max_r, num_estimate)
            
        elif dist_type == 'custom':
            # Custom radius values and their probabilities
            r_values = size_distribution.get('radii', [0.05, 0.1, 0.15])
            r_probs = size_distribution.get('probabilities', None)
            
            # Pre-generate more radii than needed
            num_estimate = int(target_solid_volume / ((4/3) * np.pi * np.mean(r_values)**3)) * 2 if self.is_3d else \
                           int(target_solid_volume / (np.pi * np.mean(r_values)**2)) * 2
            
            candidate_radii = np.random.choice(r_values, size=num_estimate, p=r_probs)
        
        # Sort radii in descending order to place larger spheres first
        candidate_radii = np.sort(candidate_radii)[::-1]
        
        for radius in candidate_radii:
            # Calculate volume of this sphere
            sphere_volume = (4/3) * np.pi * radius**3 if self.is_3d else np.pi * radius**2
            
            # Check if adding this sphere would exceed target solid volume
            if total_volume + sphere_volume > target_solid_volume:
                # Skip if we're already at target volume
                if total_volume > 0.95 * target_solid_volume:
                    break
            
            # Try to place the sphere
            placed = False
            attempts = 0
            
            while not placed and attempts < max_attempts:
                # Generate random position
                if self.is_3d:
                    new_center = np.array([
                        random.uniform(radius, self.domain_size[0] - radius),
                        random.uniform(radius, self.domain_size[1] - radius),
                        random.uniform(radius, self.domain_size[2] - radius)
                    ])
                else:
                    new_center = np.array([
                        random.uniform(radius, self.domain_size[0] - radius),
                        random.uniform(radius, self.domain_size[1] - radius)
                    ])
                
                # Check for overlap with existing spheres
                overlap = False
                
                for i, center in enumerate(centers):
                    dist = np.linalg.norm(new_center - center)
                    if dist < (radius + radii[i]):
                        overlap = True
                        break
                
                if not overlap:
                    centers.append(new_center)
                    radii.append(radius)
                    total_volume += sphere_volume
                    placed = True
                
                attempts += 1
            
            # If max attempts reached for this radius, try smaller radius
            if not placed:
                continue
        
        self.centers = np.array(centers)
        self.radii = np.array(radii)
        
        # Calculate actual porosity
        total_sphere_volume = sum([(4/3) * np.pi * r**3 for r in radii]) if self.is_3d else \
                              sum([np.pi * r**2 for r in radii])
        
        self.porosity = (total_sphere_volume / domain_volume)
        
        print(f"Generated {len(centers)} spheres with porosity {self.porosity:.4f}")
        print(f"Target porosity was {target_porosity:.4f}")
        
        return self.centers, self.radii

    def export_to_gmsh(self, filename="sphere_packing", verbose=True):
        """
        Export the sphere packing to gmsh format
        
        Parameters:
        -----------
        filename : str
            Output filename (without extension)
        verbose : bool
            Whether to print progress information
        
        Returns:
        --------
        output_file : str
            Path to the output file
        """
        if self.centers is None or self.radii is None:
            raise ValueError("No sphere packing has been generated yet.")
        
        if verbose:
            print(f"Exporting {len(self.centers)} spheres to gmsh format...")
        
        # Create geometry using pygmsh
        geom = pygmsh.occ.Geometry()
        model = geom.__enter__()
        # Create bounding box
        if self.is_3d:
            # Create a box for the domain
            box = model.add_box(
                [0, 0, 0],
                self.domain_size
            )
            # Add spheres
            spheres = []
            domain = box
            for i, (center, radius) in enumerate(zip(self.centers, self.radii)):
                print(center)
                print(radius)
                if verbose and i % 100 == 0 and i > 0:
                    print(f"Processing sphere {i}/{len(self.centers)}")
                
                sphere = model.add_ball(center, radius)
                domain = model.boolean_difference(domain, sphere)
                spheres.append(sphere)
            
            # Define the porous domain (box with spheres as holes)
            # if spheres:
            #     domain = model.boolean_difference(box, spheres)
            # else:
            #     domain = box

            # Generate mesh
            model.synchronize()
            model.add_physical(domain)
            geom.generate_mesh(dim=3)

        else:
            # For 2D, create a rectangle with circle holes
            rectangle = model.add_rectangle(
            [0, 0],  # x0, y0, z0 (lower left corner)
            self.domain_size[:2]
            )
            
            # Add circles
            circles = []
            for i, (center, radius) in enumerate(zip(self.centers, self.radii)):
                print(center)
                print(radius)
                if verbose and i % 100 == 0 and i > 0:
                    print(f"Processing circle {i}/{len(self.centers)}")
                
                # For 2D, add a small Z component
                # center_3d = np.append(center, 0)
                circle = model.add_disk(center, radius)
                circles.append(circle)
            
            # Define the porous domain (rectangle with circles as holes)
            if circles:
                domain = model.boolean_difference(rectangle, circles)
            else:
                domain = rectangle
            
            # Generate mesh
            model.synchronize()
            model.add_physical(domain)
            geom.generate_mesh(dim=2)
        
        # Write mesh to file
        output_file = f"{filename}.msh"


        gmsh.write(output_file)
        model.__exit__()
        if verbose:
            print(f"Exported mesh to {output_file} using gmsh API")
        return output_file

    def visualize(self, show_domain=True, figsize=(10, 8)):
        """
        Visualize the sphere packing
        
        Parameters:
        -----------
        show_domain : bool
            Whether to show the domain boundaries
        figsize : tuple
            Figure size (width, height) in inches
        
        Returns:
        --------
        fig : matplotlib figure
            The figure object
        """
        if self.centers is None or self.radii is None:
            raise ValueError("No sphere packing has been generated yet.")
        
        if self.is_3d:
            # For 3D visualization
            fig = plt.figure(figsize=figsize)
            ax = fig.add_subplot(111, projection='3d')
            
            # Plot spheres
            for center, radius in zip(self.centers, self.radii):
                # Plot sphere center
                ax.scatter(center[0], center[1], center[2], color='blue', alpha=0.6)
                
                # Create wireframe sphere
                u, v = np.mgrid[0:2*np.pi:20j, 0:np.pi:10j]
                x = center[0] + radius * np.cos(u) * np.sin(v)
                y = center[1] + radius * np.sin(u) * np.sin(v)
                z = center[2] + radius * np.cos(v)
                ax.plot_wireframe(x, y, z, color="blue", alpha=0.1)
            
            # Show domain boundaries
            if show_domain:
                # Create wireframe box
                x = np.array([0, self.domain_size[0]])
                y = np.array([0, self.domain_size[1]])
                z = np.array([0, self.domain_size[2]])
                
                for i in range(2):
                    for j in range(2):
                        ax.plot([x[0], x[1]], [y[j], y[j]], [z[i], z[i]], 'k-', alpha=0.3)
                        ax.plot([x[j], x[j]], [y[0], y[1]], [z[i], z[i]], 'k-', alpha=0.3)
                        ax.plot([x[j], x[j]], [y[i], y[i]], [z[0], z[1]], 'k-', alpha=0.3)
            
            ax.set_xlabel('X')
            ax.set_ylabel('Y')
            ax.set_zlabel('Z')
            ax.set_title(f'3D Sphere Packing (Porosity: {self.porosity:.4f})')
            
        else:
            # For 2D visualization
            fig, ax = plt.subplots(figsize=figsize)
            
            # Plot circles
            for center, radius in zip(self.centers, self.radii):
                circle = plt.Circle((center[0], center[1]), radius, fill=True, alpha=0.6)
                ax.add_patch(circle)
            
            # Show domain boundaries
            if show_domain:
                ax.add_patch(plt.Rectangle((0, 0), self.domain_size[0], self.domain_size[1], 
                                          fill=False, edgecolor='black', linewidth=2))
            
            ax.set_xlim(0, self.domain_size[0])
            ax.set_ylim(0, self.domain_size[1])
            ax.set_aspect('equal')
            ax.set_xlabel('X')
            ax.set_ylabel('Y')
            ax.set_title(f'2D Disk Packing (Porosity: {self.porosity:.4f})')
        
        plt.tight_layout()
        return fig
    
    def export_to_vtu(self, filename="sphere_packing"):
        """
        Export the sphere packing to VTU format (for ParaView)
        
        Parameters:
        -----------
        filename : str
            Output filename (without extension)
        
        Returns:
        --------
        output_file : str
            Path to the output file
        """
        if self.centers is None or self.radii is None:
            raise ValueError("No sphere packing has been generated yet.")
        
        # Create points and cells
        points = []
        cells = []
        
        # For each sphere, create a mesh
        for i, (center, radius) in enumerate(zip(self.centers, self.radii)):
            # Create a mesh representation of the sphere
            mesh = o3d.geometry.TriangleMesh.create_sphere(radius=radius)
            mesh.translate(center)
            
            # Get vertices and triangles from the mesh
            vertices = np.asarray(mesh.vertices)
            triangles = np.asarray(mesh.triangles)
            
            # Offset the triangle indices
            offset = len(points)
            triangles_offset = triangles + offset
            
            # Add vertices and triangles to our lists
            points.extend(vertices)
            cells.extend(triangles_offset)
        
        points = np.array(points)
        cells = np.array(cells)
        
        # Create a cells dictionary for meshio
        cells_dict = [("triangle", cells)]
        
        # Create a meshio mesh object
        mesh = meshio.Mesh(
            points=points,
            cells=cells_dict
        )
        
        # Write the mesh to a VTU file
        output_file = f"{filename}.vtu"
        mesh.write(output_file)
        
        print(f"Exported sphere packing to {output_file}")
        return output_file

    def calculate_pore_size_distribution(self, num_samples=1000):
        """
        Calculate the pore size distribution using ray casting
        
        Parameters:
        -----------
        num_samples : int
            Number of random points to sample in the domain
        
        Returns:
        --------
        pore_sizes : numpy.ndarray
            Array of pore sizes (distances to nearest sphere)
        """
        if self.centers is None or self.radii is None:
            raise ValueError("No sphere packing has been generated yet.")
        
        # Generate random points in the domain
        if self.is_3d:
            points = np.random.rand(num_samples, 3)
            points[:, 0] *= self.domain_size[0]
            points[:, 1] *= self.domain_size[1]
            points[:, 2] *= self.domain_size[2]
        else:
            points = np.random.rand(num_samples, 2)
            points[:, 0] *= self.domain_size[0]
            points[:, 1] *= self.domain_size[1]
        
        # Calculate distance to nearest sphere for each point
        pore_sizes = np.zeros(num_samples)
        
        for i, point in enumerate(points):
            distances = np.zeros(len(self.centers))
            
            for j, center in enumerate(self.centers):
                # Calculate Euclidean distance from point to sphere center
                dist = np.linalg.norm(point - center)
                
                # Adjust for sphere radius
                distances[j] = dist - self.radii[j]
            
            # Minimum distance is the pore size at this point
            # (negative values indicate the point is inside a sphere - set to 0)
            pore_sizes[i] = max(0, np.min(distances))
        
        return pore_sizes
