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
from scipy.spatial import KDTree
import multiprocessing
from concurrent.futures import ThreadPoolExecutor   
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
    
    

    # ------------------------------------------------------------------------------------------------------------------
    # 2.1. GENERATE SPHERE PACKING
    # ------------------------------------------------------------------------------------------------------------------

    def generate(self, **kwargs):
        """
        Generate sphere packing with specified parameters. By default, porosity is 0.4
        and max_attempts is 1000 per sphere.

        Parameters:
        -----------
        **kwargs: dict
            Additional parameters for the sphere packing.
        
        Returns:
        --------
        bool
            Success of the generation process.
        """

        if 'size_distribution' not in kwargs:
            raise ValueError("Size distribution must be specified for sphere packing.")
        
        # Get parameters
        size_distribution = kwargs.get('size_distribution')
        target_porosity = kwargs.get('target_porosity', 0.4)
        max_attempts = kwargs.get('max_attempts', 1000)
        batch_size = kwargs.get('batch_size')
        move_factor = kwargs.get('move_factor')
        margin = kwargs.get('margin')

        self.generate_packing(size_distribution, target_porosity, max_attempts, batch_size, move_factor, margin)
        return True



    # ------------------------------------------------------------------------------------------------------------------
    # 2.2. GENERATE SPHERE PACKING
    # ------------------------------------------------------------------------------------------------------------------

    def generate_packing(self, size_distribution, target_porosity, max_attempts, batch_size, move_factor, margin):
        """
        Generate a sphere packing with significant performance optimizations.
        
        Parameters:
        -----------
        size_distribution: dict
            Dictionary with the parameters of the size distribution:
            - 'type': 'monodisperse' or 'lognormal' or 'normal' or 'uniform' or 'custom'
            - Additional parameters depending on type
        target_porosity: float
            Target porosity (void fraction) of the sphere packing.
        max_attempts: int
            Maximum number of attempts before giving up.
        batch_size: int
            Number of random guesses per loop
        move_factor: float
            Force coefficient for relaxation packing
        margin: float
            Margin between spheres, other spheres and boundary

        Returns:
        --------
        centers : numpy.ndarray
            Array of sphere centers.
        radii : numpy.ndarray
            Array of sphere radii.
        """
        # Calculate target volume
        dim = 3 if self.is_3d else 2
        domain_volume = np.prod(self.domain_size[:dim])
        target_sphere_volume = target_porosity * domain_volume
        total_sphere_volume = 0

        # Initialize arrays and spatial data structure
        centers = []
        radii = []
        
        # Generate candidate radii based on distribution type
        candidate_radii = self._generate_radius_distribution(size_distribution, target_sphere_volume)

        # Find max possible radius for overlap check
        dist_type = size_distribution.get('type')

        if dist_type == 'monodisperse':
            max_radius = size_distribution.get('radius')
        elif dist_type == 'custom':
            max_radius = np.max(size_distribution.get('radii'))
        else:
            max_radius = size_distribution.get('max_radius')
        
        # Shuffle radii for more diversity. Useless for monodisperse but 
        # it's too fast to care about it
        np.random.shuffle(candidate_radii)
        
        # Initialize spatial data structure for quick overlap checks
        spatial_tree = None
        max_concurrent_checks = multiprocessing.cpu_count()

        # Counter for relaxation frequency
        sphere_count_since_relax = 0
        relax_frequency = 10  # Relax after adding this many spheres
        failed_attempt = False # Relax at every step after the first failed attempt

        for radius in candidate_radii:
            # Calculate sphere volume
            sphere_volume = (4/3) * np.pi * radius**3 if self.is_3d else np.pi * radius**2
            
            # Check if adding this sphere would exceed target volume
            if total_sphere_volume + sphere_volume > target_sphere_volume:
                if total_sphere_volume > 0.98 * target_sphere_volume:  # Close enough
                    break
                continue
            
            # Apply relaxation to improve packing periodically
            if (len(centers) > 10 and sphere_count_since_relax >= relax_frequency) or failed_attempt:
                # Convert centers to numpy array for relaxation
                centers_array = np.array(centers)
                radii_array = np.array(radii)
                
                # Apply relaxation
                centers_array, radii_array = self._relax_packing(centers_array, radii_array, margin, dim, move_factor)
                
                # Convert back to lists
                centers = centers_array.tolist()
                radii = radii_array.tolist()
                
                # Rebuild spatial tree after relaxation
                if len(centers) > 0:
                    spatial_tree = KDTree(np.array(centers))
                else:
                    spatial_tree = None
                    
                # Reset counter
                sphere_count_since_relax = 0

            # Try to place the sphere using optimized approach
            placed = False
            attempts_left = max_attempts
            
            while not placed and attempts_left > 0:
                # Generate batches of positions for parallel checking
                batch_attempts = min(batch_size, attempts_left)
                attempts_left -= batch_attempts
                
                # Generate random centers for this batch
                batch_centers = np.array([
                    [random.uniform(radius + margin, self.domain_size[i] - (radius + margin)) 
                    for i in range(dim)]
                    for _ in range(batch_attempts)
                ])
                
                # If we have existing spheres, use spatial tree for efficient overlap detection
                if len(centers) > 0 and spatial_tree is None:
                    # Build tree only once we have enough spheres
                    spatial_tree = KDTree(np.array(centers))
                
                # Check for overlaps in parallel
                if spatial_tree is not None:
                    # Use batch query to find any potential overlaps
                    with ThreadPoolExecutor(max_workers=max_concurrent_checks) as executor:
                        overlap_results = list(executor.map(
                            lambda pos: self._check_overlap(pos, radius, spatial_tree, centers, radii, max_radius, margin),
                            batch_centers
                        ))
                    
                    # Find first non-overlapping position
                    for i, (overlaps, position) in enumerate(zip(overlap_results, batch_centers)):
                        if not overlaps:
                            centers.append(position.tolist())
                            radii.append(radius)
                            
                            # Update the spatial tree with the new point
                            spatial_tree = KDTree(np.array(centers))
                            
                            total_sphere_volume += sphere_volume
                            placed = True
                            sphere_count_since_relax += 1
                            break
                else:
                    # For the first few spheres, we don't need a spatial tree
                    for position in batch_centers:
                        overlap = False
                        
                        for i, center in enumerate(centers):
                            dist = np.linalg.norm(position - center)
                            if dist < radii[i] + radius + margin:
                                overlap = True
                                break
                        
                        if not overlap:
                            centers.append(position)
                            radii.append(radius)
                            total_sphere_volume += sphere_volume
                            placed = True
                            sphere_count_since_relax += 1
                            break
            
            # If we couldn't place this radius, continue to the next one
            if not placed:
                failed_attempt = True
                continue

        # Apply one final relaxation 
        if len(centers) > 10:
            centers_array = np.array(centers)
            radii_array = np.array(radii)
            centers_array, radii_array = self._relax_packing(centers_array, radii_array, margin, dim, move_factor)
            centers = centers_array
            radii = radii_array

        # Update class attributes
        self.centers = np.array(centers)
        self.radii = np.array(radii)
        self.porosity = total_sphere_volume / domain_volume

        # Log the results
        logging.info(f"Generated {len(centers)} spheres with porosity {self.porosity:.3f}.")
        logging.info(f"Target porosity was {target_porosity:.3f}")

        return self.centers, self.radii



    # ------------------------------------------------------------------------------------------------------------------
    # 2.3. ASSIGN MATERIAL AND ZONE INFORMATION
    # ------------------------------------------------------------------------------------------------------------------

    def assign_material_and_zone(self, grid, resolution):
        """
        Assign material and zone information to each grid point.

        Parameters:
        -----------
        grid: numpy.ndarray
            Array of grid points in the domain.

        Returns:
        --------
        material_data: numpy.ndarray
            Material ID for each grid point (1=matrix, 2=pore).
        zone_data: numpy.ndarray
            Zone ID for each grid point (1=matrix, 2=pore).
        """

        if self.centers is None or self.radii is None:
            raise ValueError("Sphere packing not generated yet.")

        # Initialize arrays
        material_data = np.ones(len(grid), dtype=int) # Matrix by default
        zone_data = np.ones(len(grid), dtype=int) # Matrix by default

        # Find grid points inside each sphere
        for i, center in enumerate(self.centers):

            # Find grid points inside the sphere
            dist = np.linalg.norm(grid - center, axis=1)
            inside = dist < self.radii[i]

            # Update material and zone data
            material_data[inside] = 2 # Pore = 1
            zone_data[inside] = 1 # Unique ID per sphere

        # Reshape to match the grid resolution
        material_data = material_data.reshape(resolution, order='F')
        zone_data = zone_data.reshape(resolution, order='F')
        
        logging.info(f"Material data shape: {material_data.shape}, unique values: {np.unique(material_data)}")
        logging.info(f"Zone data shape: {zone_data.shape}, unique values: {np.unique(zone_data)}")
        
        return material_data, zone_data



    # ------------------------------------------------------------------------------------------------------------------
    # ------------------------------------------------------------------------------------------------------------------
    # UTILS
    # ------------------------------------------------------------------------------------------------------------------
    # ------------------------------------------------------------------------------------------------------------------



    # ------------------------------------------------------------------------------------------------------------------
    # 2.4. GENERATE RADIUS DISTRIBUTION
    # ------------------------------------------------------------------------------------------------------------------

    def _generate_radius_distribution(self, size_distribution, target_sphere_volume):
        """
        Generate the radius distribution based on the specified parameters.
        
        Parameters:
        -----------
        size_distribution: dict
            Distribution specification.
        target_sphere_volume: float
            Target volume for spheres.
            
        Returns:
        --------
        numpy.ndarray
            Array of candidate radii.
        """

        dist_type = size_distribution.get('type', 'monodisperse')
        
        if dist_type == 'monodisperse':
            radius = size_distribution.get('radius', 0.1)
            # Estimate number needed with buffer
            num_estimate = int(target_sphere_volume / ((4/3) * np.pi * radius**3) * 2) if self.is_3d else \
                        int(target_sphere_volume / (np.pi * radius**2) * 2)
            candidate_radii = np.full(num_estimate, radius)
        
        elif dist_type == 'lognormal':
            mean = size_distribution.get('mean', 0.1)
            sigma = size_distribution.get('sigma', 0.2)
            min_r = size_distribution.get('min_radius', mean/3)
            max_r = size_distribution.get('max_radius', mean*3)
            
            # Estimate number with buffer
            num_estimate = int(target_sphere_volume / ((4/3) * np.pi * mean**3) * 2) if self.is_3d else \
                        int(target_sphere_volume / (np.pi * mean**2) * 2)
            
            # Generate from lognormal distribution
            sig = sigma
            scale = np.exp(np.log(mean) - sig**2)  # Scale parameter to get desired mean
            candidate_radii = np.atleast_1d(lognorm.rvs(sig, scale=scale, size=num_estimate))
            
            # Filter radii within bounds
            candidate_radii = candidate_radii[(candidate_radii >= min_r) & (candidate_radii <= max_r)]
        
        elif dist_type == 'normal':
            mean = size_distribution.get('mean', 0.1)
            sigma = size_distribution.get('sigma', 0.1)
            min_r = size_distribution.get('min_radius', mean/3)
            max_r = size_distribution.get('max_radius', mean*3)
            
            # Estimate number with buffer
            num_estimate = int(target_sphere_volume / ((4/3) * np.pi * mean**3) * 2) if self.is_3d else \
                        int(target_sphere_volume / (np.pi * mean**2) * 2)
            
            # Generate from normal distribution
            candidate_radii = np.random.normal(mean, sigma, num_estimate)
            
            # Filter radii within bounds
            candidate_radii = candidate_radii[(candidate_radii >= min_r) & (candidate_radii <= max_r)]
        
        elif dist_type == 'uniform':
            min_r = size_distribution.get('min_radius', 0.05)
            max_r = size_distribution.get('max_radius', 0.25)
            
            # Estimate number with buffer
            num_estimate = int(target_sphere_volume / ((4/3) * np.pi * min_r**3) * 2) if self.is_3d else \
                        int(target_sphere_volume / (np.pi * min_r**2) * 2)
            
            # Generate from uniform distribution
            candidate_radii = np.random.uniform(min_r, max_r, num_estimate)
        
        elif dist_type == 'custom':
            # Custom radius values and their probabilities
            custom_radii = size_distribution.get('radii', [0.05, 0.1, 0.15])
            custom_probs = size_distribution.get('probabilities', None)
            
            # Estimate number with buffer
            num_estimate = int(target_sphere_volume / ((4/3) * np.pi * min(custom_radii)**3) * 2) if self.is_3d else \
                        int(target_sphere_volume / (np.pi * min(custom_radii)**2) * 2)
            
            # Generate from custom distribution
            candidate_radii = np.random.choice(custom_radii, size=num_estimate, p=custom_probs)
        
        else:
            raise ValueError(f"Unknown distribution type: {dist_type}. Use 'monodisperse', 'lognormal', 'normal', 'uniform', or 'custom'.")
        
        return candidate_radii



    # ------------------------------------------------------------------------------------------------------------------
    # 2.5. CHECK OVERLAP
    # ------------------------------------------------------------------------------------------------------------------

    def _check_overlap(self, position, radius, spatial_tree, centers, radii, max_radius, margin):
        """
        Check if a sphere overlaps with existing spheres using spatial tree.
        
        Parameters:
        -----------
        position: numpy.ndarray
            Center position of the sphere to check.
        radius: float
            Radius of the sphere to check.
        spatial_tree: scipy.spatial.cKDTree
            KD-tree of existing sphere centers.
        centers: list
            List of existing center positions.
        radii: list
            List of existing sphere radii.
        max_radius: float
            Maximum radius of the distribution.
        margin: float
            Extra margin to prevent touching.
            
        Returns:
        --------
        bool
            True if overlap exists, False otherwise.
        """

        # Query the tree for potential overlaps - only check spheres within possible overlap distance
        query_radius = radius + max_radius + margin

        # Find all points within query radius
        indices = spatial_tree.query_ball_point(position, query_radius)
    
        # Check each potential overlap
        for idx in indices:
            dist = np.linalg.norm(position - centers[idx])
            if dist < radius + radii[idx] + margin:
                return True
        
        return False



    # ------------------------------------------------------------------------------------------------------------------
    # 2.6. RELAX PACKING
    # ------------------------------------------------------------------------------------------------------------------

    def _relax_packing(self, centers, radii, margin, dim, move_factor, iterations=3):
        """
        Apply relaxation to improve sphere packing.
        
        Parameters:
        -----------
        centers: numpy.ndarray
            Array of sphere centers.
        radii: numpy.ndarray
            Array of sphere radii.
        margin: float
            Safety margin.
        dim: int
            Dimension of the problem.
        move_factor: float
            'Rigidity' of the spring, how much to move spheres.
        iterations: int
            Number of relaxation iterations. 3 by default.
            
        Returns:
        --------
        tuple
            Updated centers and radii.
        """
        
        for _ in range(iterations):
            tree = KDTree(centers)

            # For each sphere, find overlaps and calculate repulsion forces
            new_centers = centers.copy()
            max_radius = np.max(radii)
            
            for i, (center, radius) in enumerate(zip(centers, radii)):
                # Get all potential overlaps
                query_radius = radius + max_radius + margin
                indices = tree.query_ball_point(center, query_radius)
                
                # Remove self from indices
                indices = [idx for idx in indices if idx != i]
                
                if not indices:
                    continue
                    
                # Calculate repulsion forces
                forces = np.zeros(dim)
                for idx in indices:
                    other_center = centers[idx]
                    other_radius = radii[idx]
                    
                    # Vector from other sphere to this one
                    direction = center - other_center
                    distance = np.linalg.norm(direction)
                    
                    # Check for overlap
                    min_distance = radius + other_radius + margin
                    if distance < min_distance:
                        # Normalize direction and calculate force
                        if distance > 0:  # Avoid division by zero
                            direction = direction / distance
                        else:
                            # If centers are identical, move in random direction
                            direction = np.random.uniform(-1, 1, dim)
                            direction = direction / np.linalg.norm(direction)
                        
                        # Force proportional to overlap
                        force = direction * (min_distance - distance) * move_factor
                        forces += force
                
                # Apply forces to move sphere
                new_position = center + forces
                
                # Keep within bounds
                for j in range(dim):
                    new_position[j] = max(radius + margin, min(self.domain_size[j] - (radius + margin), new_position[j]))
                    
                new_centers[i] = new_position
            
            # Update centers
            centers = new_centers
        
        return centers, radii



    # ------------------------------------------------------------------------------------------------------------------
    # 2.7. CALCULATE RADIUS DISTRIBUTION
    # ------------------------------------------------------------------------------------------------------------------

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



    # ------------------------------------------------------------------------------------------------------------------
    # 2.8. VISUALIZE
    # ------------------------------------------------------------------------------------------------------------------

    def visualize(self):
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


