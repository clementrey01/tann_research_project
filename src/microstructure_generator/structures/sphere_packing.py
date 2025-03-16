"""
========================================================================================================================
SPHERE PACKING GENERATOR
========================================================================================================================
Description:
------------
This module contains the SpherePacking class, which generates random sphere packings with various size distributions.
"""


# ----------------------------------------------------------------------------------------------------------------------
# 1. IMPORT LIBRARIES
# ----------------------------------------------------------------------------------------------------------------------

import numpy as np
import logging
import random
from scipy.stats import lognorm
from .base_structure import BaseStructure


# ----------------------------------------------------------------------------------------------------------------------
# 2. SPHERE PACKING GENERATOR
# ----------------------------------------------------------------------------------------------------------------------

class SpherePacking(BaseStructure):
    """
    Sphere packing for microstructure generator.
    
    Generates random sphere packings with various size distributions.
    """

    def __init__(self, domain_size=[1.0, 1.0, 1.0], is_3d=True):
        """
        Initialize the sphere packing generator.
        
        Parameters:
        -----------
        domain_size: list or tuple
            Size of the domain in each dimensions (x, y, z) or (x, y) for 2D.
        is_3d: bool
            True for sphere packing, False for circle packing.
        """
        super().__init__(domain_size, is_3d)

        self.centers = None
        self.radii = None
        self.radii = None
    
    

    # ------------------------------------------------------------------------------------------------------------------
    # 2.1. GENERATE SPHERE PACKING
    # ------------------------------------------------------------------------------------------------------------------

    def generate(self, mode='monodisperse', **kwargs):
        """
        Generate sphere packing with specified parameters. By default, porosity is 0.4
        and max_attempts is 10000 for monodisperse packing and 1000 for polydisper packing.

        Parameters:
        -----------
        mode: str
            'monodisperse' or 'polydisperse'
        **kwargs: dict
            Additional parameters for the sphere packing.
        
        Returns:
        --------
        bool
            Success of the generation process.
        """

        # Check mode
        if mode == 'monodisperse':
            if 'radius' not in kwargs:
                raise ValueError("Radius must be specified for monodisperse sphere packing.")
            
            # Get parameters
            radius = kwargs.get('radius')
            target_porosity = kwargs.get('porosity', 0.4)
            max_attempts = kwargs.get('max_attempts', 10000)

            self.generate_monodisperse(radius, target_porosity, max_attempts)
            return True
        
        elif mode == 'polydisperse':
            if 'size_distribution' not in kwargs:
                raise ValueError("Size distribution must be specified for polydisperse sphere packing.")
            
            # Get parameters
            size_distribution = kwargs.get('size_distribution')
            target_porosity = kwargs.get('porosity', 0.4)
            max_attempts = kwargs.get('max_attempts', 1000)

            self.generate_polydisperse(size_distribution, target_porosity, max_attempts)
            return True
        
        else:
            raise ValueError(f"Unknown mode: {mode}. Use 'monodisperse' or 'polydisperse'.")
        
    

    # ------------------------------------------------------------------------------------------------------------------
    # 2.2. GENERATE MONODISPERSE SPHERE PACKING
    # ------------------------------------------------------------------------------------------------------------------

    def generate_monodisperse(self, radius, target_porosity=0.4, max_attempts=10000):
        """
        Generate a monodisperse sphere packing. By default, the target porosity is 0.4
        and the maximum number of attempts is 10000. 
        
        The sphere packing will try to fit the number of spheres that will give the target porosity 
        within the maximum number of attempts specified.

        Parameters:
        -----------
        radius: float
            Radius of the spheres.
        target_porosity: float
            Target porosity (void fraction) of the sphere packing.
        max_attempts: int
            Maximum number of attempts before giving up.
        
        Returns:
        --------
        centers : numpy.ndarray
            Array of sphere centers.
        radii : numpy.ndarray
            Array of sphere radii.
        """

        # Calculate target number of spheres from porosity
        dim = 3 if self.is_3d else 2
        domain_volume = np.prod(self.domain_size[:dim])
        sphere_volume = (4/3) * np.pi * radius**3 if self.is_3d else np.pi * radius**2
        target_num_spheres = np.ceil(target_porosity * domain_volume / sphere_volume)

        # Initialize arrays
        centers = []
        attempts = 0

        # Voxel grid for fast neighbor checking
        voxel_grid_size = 2 * radius
        voxel_grid = {}

        # Offsets for checking neighboring voxels
        neighbor_offsets = np.array(
            [[dx, dy, dz] for dx in [-1, 0, 1] for dy in [-1, 0, 1] for dz in ([-1, 0, 1] if self.is_3d else [0])]
        )

        while len(centers) < target_num_spheres and attempts < max_attempts:
            
             # Generate a random center in the domain bounds, in the correct dimensions
            new_center = np.array(
                [random.uniform(radius, self.domain_size[i] - radius) for i in range(dim)]
            )

            # Check if the new sphere overlaps with any existing spheres
            grid_key = tuple((new_center // voxel_grid_size).astype(int)) # Position in the grid
            overlap = False

            # Check neighboring voxels and break if overlap
            for offset in neighbor_offsets:
                neighbor_key = tuple(np.array(grid_key) + offset[:dim])
                if neighbor_key in voxel_grid:
                    for neighbor in voxel_grid[neighbor_key]:
                        if np.linalg.norm(new_center - neighbor) < 2 * radius - 1e-6:
                            overlap = True
                            break
                if overlap:
                    break

            # If no overlap, add the sphere to the packing
            if not overlap:
                centers.append(new_center)
                if grid_key not in voxel_grid:
                    voxel_grid[grid_key] = []
                voxel_grid[grid_key].append(new_center)
            
            attempts += 1
        
        # Update class attributes
        self.centers = np.array(centers)
        self.radii = np.ones(len(centers)) * radius
        total_sphere_volume = len(centers) * sphere_volume
        self.porosity = total_sphere_volume / domain_volume

        # Log the results
        logging.info(f"Generated {len(centers)} spheres with porosity {self.porosity:.3f}.")
        logging.info(f"Target porosity was {target_porosity:.3f}")

        return self.centers, self.radii
    


    # ------------------------------------------------------------------------------------------------------------------
    # 2.3. GENERATE POLYDISPERSE SPHERE PACKING
    # ------------------------------------------------------------------------------------------------------------------

    def generate_polydisperse(self, size_distribution, target_porosity=0.4, max_attempts=1000):
        """
        Generate a polydisperse sphere packing. By default, the target porosity is 0.4
        and the maximum number of attempts per sphere is 1000.

        The sphere packing will try to fit the number of spheres that will give the target porosity
        within the maximum number of attempts specified.

        Parameters:
        -----------
        size_distribution: dict
            Dictionary with the parameters of the size distribution:
            - 'type': 'lognormal' or 'normal' or 'uniform' or 'custom'
            - Additional parameters depending on type:
                - 'mean', 'sigma', 'min_radius', 'max_radius' for lognormal and normal
                - 'min_radius', 'max_radius' for uniform
                - 'radii', 'probabilities' for custom
        target_porosity: float
            Target porosity (void fraction) of the sphere packing.
        max_attempts: int
            Maximum number of attempts before giving up.

        Returns:
        --------
        centers : numpy.ndarray
            Array of sphere centers.
        radii : numpy.ndarray
            Array of sphere radii.
        """

        # Calculate target volume of porosities
        dim = 3 if self.is_3d else 2
        domain_volume = np.prod(self.domain_size[:dim])
        total_sphere_volume = 0
        target_sphere_volume = target_porosity * domain_volume

        # Initialize arrays
        centers = []
        radii = []
        
        # Generate radii distribution
        dist_type = size_distribution.get('type', 'uniform')

        if dist_type == 'lognormal':
            mean = size_distribution.get('mean', 0.1)
            sigma = size_distribution.get('sigma', 0.2)
            min_r = size_distribution.get('min_radius', mean/3)
            max_r = size_distribution.get('max_radius', mean*3)

            # Pre-generate more radii than needed
            num_estimate = int(target_sphere_volume / ((4/3) * np.pi * mean**3) * 2) if self.is_3d else \
                           int(target_sphere_volume / (np.pi * mean**2) * 2)
            
            # Generate from lognormal distribution
            sig = sigma
            scale = np.exp(np.log(mean) - sig**2) # Scale parameter to get desired mean
            candidate_radii = np.atleast_1d(lognorm.rvs(sig, scale=scale, size=num_estimate))

            # Filter radii within bounds
            candidate_radii = candidate_radii[(candidate_radii >= min_r) & (candidate_radii <= max_r)]


        elif dist_type == 'normal':
            mean = size_distribution.get('mean', 0.1)
            sigma = size_distribution.get('sigma', 0.1)
            min_r = size_distribution.get('min_radius', mean/3)
            max_r = size_distribution.get('max_radius', mean*3)

            # Pre-generate more radii than needed
            num_estimate = int(target_sphere_volume / ((4/3) * np.pi * mean**3) * 2) if self.is_3d else \
                           int(target_sphere_volume / (np.pi * mean**2) * 2)
            
            # Generate from normal distribution
            candidate_radii = np.random.normal(mean, sigma, num_estimate)

            # Filter radii within bounds
            candidate_radii = candidate_radii[(candidate_radii >= min_r) & (candidate_radii <= max_r)]
        

        elif dist_type == 'uniform':
            min_r = size_distribution.get('min_radius', 0.05)
            max_r = size_distribution.get('max_radius', 0.25)

            # Pre-generate more radii than needed
            num_estimate = int(target_sphere_volume / ((4/3) * np.pi * min_r**3) * 2) if self.is_3d else \
                           int(target_sphere_volume / (np.pi * min_r**2) * 2)
            
            # Generate from uniform distribution
            candidate_radii = np.random.uniform(min_r, max_r, num_estimate)
        

        elif dist_type == 'custom':
            # Custom radius values and their probabilities
            custom_radii = size_distribution.get('radii', [0.05, 0.1, 0.15])
            custom_probs = size_distribution.get('probabilities', None)

            # Pre-generate more radii than needed
            num_estimate = int(target_sphere_volume / ((4/3) * np.pi * min(custom_radii)**3) * 2) if self.is_3d else \
                           int(target_sphere_volume / (np.pi * min(custom_radii)**2) * 2)
            
            # Generate from custom distribution
            candidate_radii = np.random.choice(custom_radii, size=num_estimate, p=custom_probs)
        
        else:
            raise ValueError(f"Unknown distribution type: {dist_type}. Use 'lognormal', 'normal', 'uniform', or 'custom'.")
        
        # Sort radii in descending order for easier fitting
        candidate_radii = np.sort(candidate_radii)[::-1]

        for radius in candidate_radii:
            # Calculate volume of the sphere
            sphere_volume = (4/3) * np.pi * radius**3 if self.is_3d else np.pi * radius**2

            # Check if adding this sphere would exceed the target volume
            if total_sphere_volume + sphere_volume > target_sphere_volume:
                if total_sphere_volume > 0.98 * target_sphere_volume: # Close enough
                    break
                continue

            # Try to place the sphere
            attempts = 0
            placed = False

            while not placed and attempts < max_attempts:
                # Generate a random center in the domain bounds, in the correct dimensions
                new_center = np.array(
                    [random.uniform(radius, self.domain_size[i] - radius) for i in range(dim)]
                )

                # Check if the new sphere overlaps with any existing spheres
                overlap = False

                for i, center in enumerate(centers):
                    dist = np.linalg.norm(new_center - center)
                    if dist < radii[i] + radius:
                        overlap = True
                        break
                
                # If no overlap, add the sphere to the packing
                if not overlap:
                    centers.append(new_center)
                    radii.append(radius)
                    total_sphere_volume += sphere_volume
                    placed = True

                attempts += 1
            
            # If sphere was not placed, try smaller radius
            if not placed:
                continue


        # Update class attributes
        self.centers = np.array(centers)
        self.radii = np.array(radii)
        self.porosity = total_sphere_volume / domain_volume

        # Log the results
        logging.info(f"Generated {len(centers)} spheres with porosity {self.porosity:.3f}.")
        logging.info(f"Target porosity was {target_porosity:.3f}")

        return self.centers, self.radii
    


    # ------------------------------------------------------------------------------------------------------------------
    # 2.4. ASSIGN MATERIAL AND ZONE INFORMATION
    # ------------------------------------------------------------------------------------------------------------------

    def assign_material_and_zone(self, grid):
        """
        Assign material and zone information to each grid point.

        Parameters:
        -----------
        grid: numpy.ndarray
            Array of grid points in the domain.

        Returns:
        --------
        material_data: numpy.ndarray
            Material ID for each grid point (0=matrix, 1=pore).
        zone_data: numpy.ndarray
            Zone ID for each grid point (0=matrix, >0=specific pore ID).
        """

        if self.centers is None or self.radii is None:
            raise ValueError("Sphere packing not generated yet.")

        # Initialize arrays
        material_data = np.zeros(len(grid), dtype=int) # Matrix by default
        zone_data = np.zeros(len(grid), dtype=int) # Matrix by default

        # Find grid points inside each sphere
        for i, center in enumerate(self.centers):

            # Find grid points inside the sphere
            dist = np.linalg.norm(grid - center, axis=1)
            inside = dist < self.radii[i]

            # Update material and zone data
            material_data[inside] = 1 # Pore = 1
            zone_data[inside] = i + 1 # Unique ID per sphere
        
        return material_data, zone_data
    


    # ------------------------------------------------------------------------------------------------------------------
    # 2.5. CALCULATE RADIUS DISTRIBUTION
    # ----------------------------------------------------------------------------------------------------------------

    def calculate_radius_distribution(self):
        """
        Calculate the radius distribution of the spheres.

        Returns:
        --------
        radii: numpy.ndarray
            Array of sphere radii.
        """

        if self.radii is None:
            raise ValueError("Sphere packing not generated yet.")
        
        return self.radii



    def visualize(self, show_domain=True, figsize=(10, 8)):
        """
        Visualize the sphere packing.
        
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
        # This is a placeholder that will be implemented in visualization/visualizer.py
        # We'll just return the necessary data for visualization
        return {
            'centers': self.centers, 
            'radii': self.radii,
            'domain_size': self.domain_size,
            'is_3d': self.is_3d,
            'porosity': self.porosity
        }