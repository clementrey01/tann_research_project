import numpy as np
import matplotlib.pyplot as plt
import open3d as o3d
import meshio
import random
from scipy.stats import lognorm
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class SpherePacking:
    def __init__(self, domain_size=[1.0, 1.0, 1.0], is_3d=True):
        """
        Requires `meshio` for exporting VTK files.
        Initialize sphere packing generator
        
        Parameters:
        -----------
        domain_size : list or tuple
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

        logging.info(f"Generated {len(centers)} spheres with porosity {self.porosity:.4f}")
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
        
        logging.info(f"Generated {len(centers)} spheres with porosity {self.porosity:.4f}")
        logging.info(f"Target porosity was {target_porosity:.4f}")
        
        return self.centers, self.radii

    def visualize(self, show_domain=True, figsize=(10, 8)):
        """
        Visualize the sphere packing (requires matplotlib)
        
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
    
    def create_voxel_grid(self, resolution = [100, 100, 100]):
        """
        Create a regular grid of points within the domain
        
        Parameters:
        -----------
        resolution : list
            Number of points in each dimension
        
        Returns:
        --------
        grid : numpy.ndarray
            Array of grid points
        """
        if self.is_3d:
            x = np.linspace(0, self.domain_size[0], resolution[0])
            y = np.linspace(0, self.domain_size[1], resolution[1])
            z = np.linspace(0, self.domain_size[2], resolution[2])
            grid = np.array(np.meshgrid(x, y, z)).T.reshape(-1, 3)
        else:
            x = np.linspace(0, self.domain_size[0], resolution[0])
            y = np.linspace(0, self.domain_size[1], resolution[1])
            grid = np.array(np.meshgrid(x, y)).T.reshape(-1, 2)

        return grid

    def assign_material_and_zone(self, grid):
        """
        Associe chaque point de la grille à un matériau et une zone.
        - Matériau : 0 = matrice (fond), 1 = sphères/cercle (porosités)
        - Zone : 0 = matrice, >0 = ID de la sphère/cercle
        """
        material_data = np.zeros(len(grid), dtype=int)  # Matrice = 0
        zone_data = np.zeros(len(grid), dtype=int)  # Matrice = 0

        for i, center in enumerate(self.centers):
            distances = np.linalg.norm(grid - center, axis=1)
            inside = distances < self.radii[i]
            material_data[inside] = 1  # 1 = porosité
            zone_data[inside] = i + 1  # ID unique pour chaque sphère/cercle

        return material_data, zone_data

    def export_vtk_structured(self, filename, grid, data, name, resolution):
        """
        Exports a structured grid with scalar data to VTK format.
        
        Parameters:
        -----------
        filename : str
            The output VTK filename.
        grid : numpy.ndarray
            The structured grid points (Nx3 for 3D, Nx2 for 2D).
        data : numpy.ndarray
            The scalar field values associated with each point.
        name : str
            The name of the scalar field.
        resolution : list
            The resolution of the grid in each direction.
        """
        if not isinstance(filename, str):
            raise TypeError(f"Expected filename to be a string, got {type(filename)} instead")

        if len(resolution) == 3:
            nx, ny, nz = resolution
        else:
            nx, ny, nz = resolution[0], resolution[1], 1
        
        with open(filename, 'w') as f:
            f.write("# vtk DataFile Version 3.0\n")
            f.write("VTK structured grid\n")
            f.write("ASCII\n")
            f.write("DATASET STRUCTURED_POINTS\n")
            f.write(f"DIMENSIONS {nx} {ny} {nz}\n")
            
            # Assume uniform spacing
            x_spacing = np.ptp(grid[:, 0]) / (nx - 1) if nx > 1 else 1
            y_spacing = np.ptp(grid[:, 1]) / (ny - 1) if ny > 1 else 1
            z_spacing = np.ptp(grid[:, 2]) / (nz - 1) if nz > 1 else 1
            f.write(f"ORIGIN {grid[:, 0].min()} {grid[:, 1].min()} {grid[:, 2].min() if len(grid[0]) == 3 else 0}\n")
            f.write(f"SPACING {x_spacing} {y_spacing} {z_spacing}\n")
            
            # Write scalar field
            f.write(f"POINT_DATA {nx * ny * nz}\n")
            f.write(f"SCALARS {name} int 1\n")
            f.write("LOOKUP_TABLE default\n")
            
            for value in data:
                f.write(f"{value}\n")

        print(f"Exported {filename} successfully.")


    def generate_material_and_zone_vtk(self, resolution, filename_):
        """
        Génère les fichiers materialID.vtk et zoneID.vtk
        """
        if not isinstance(filename_, str):
            raise TypeError(f"Expected filename to be a string, got {type(filename_)} instead")

        grid = self.create_voxel_grid(resolution)
        material_data, zone_data = self.assign_material_and_zone(grid)
        material_filename = filename_ + "materialID.vtk"
        zone_filename = filename_ + "zoneID.vtk"
        self.export_vtk_structured(material_filename, grid, material_data, "materialID", resolution)
        self.export_vtk_structured(zone_filename, grid, zone_data, "zoneID", resolution)

    def calculate_radius_distribution(self):
        """
        Calculate the radius distribution of the spheres
        
        Returns:
        --------
        radius_distribution : numpy.ndarray
            Array of sphere radii
        """
        if self.radii is None:
            raise ValueError("No sphere packing has been generated yet.")
        
        # Plot radius distribution
        plt.figure(figsize=(8, 6))
        plt.hist(self.radii, bins=30, edgecolor='black', alpha=0.7)
        plt.xlabel('Radius')
        plt.ylabel('Frequency')
        plt.title('Radius Distribution')
        plt.grid(alpha=0.3)
        plt.show()
