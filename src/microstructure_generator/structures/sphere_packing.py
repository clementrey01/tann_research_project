"""
========================================================================================================================
SPHERE PACKING GENERATOR
========================================================================================================================
Description:
------------
This module contains the SpherePacking class, which generates random sphere packings with various size distributions.
"""

import numpy as np
import logging
import scipy.stats as stats
from scipy.spatial import KDTree
from typing import TypeVar
from .base_structure import BaseStructure 

KDTreeType = TypeVar("KDTreeType", bound=KDTree)


class SpherePacking(BaseStructure):
    """
    Sphere packing for microstructure generator.

    Generates random sphere packings with various size distributions.
    """

    def __init__(
        self,
        domain_size: tuple[float, float] | tuple[float, float, float],
        is_3d: bool,
    ) -> None:
        """
        Initialize the sphere packing generator.

        Parameters:
        -----------
        domain_size : tuple[float, float] | tuple[float, float, float]
            Size of the domain in the x, y, and optionally z directions.
        is_3d : bool
            Flag to indicate if the microstructure is 3D.
        """
        super().__init__(domain_size, is_3d)

    def generate(self, **kwargs) -> bool:
        """
        Generate sphere packing with specified parameters.
        Necessary parameters can be found in README and in example parameter files.

        Parameters:
        -----------
        **kwargs: dict
            Additional parameters for the sphere packing.

        Returns:
        --------
        bool
            Success of the generation process.
        """
        logger = kwargs["logger"]
        if "size_distribution" not in kwargs:
            logger.error("Size distribution must be specified for sphere packing")
            raise ValueError("Size distribution must be specified for sphere packing.")

        # Get parameters
        size_distribution = kwargs["size_distribution"]
        target_porosity = kwargs["target_porosity"]
        max_attempts = kwargs["max_attempts"]
        batch_size = kwargs["batch_size"]
        move_factor = kwargs["move_factor"]
        margin = kwargs["margin"]

        self.generate_packing(
            logger,
            size_distribution,
            target_porosity,
            max_attempts,
            batch_size,
            move_factor,
            margin,
        )
        return True

    def generate_packing(
        self,
        logger: logging.Logger,
        size_distribution: dict,
        target_porosity: float,
        max_attempts: int,
        batch_size: int,
        move_factor: float,
        margin: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Generate a sphere packing with significant performance optimizations.

        Parameters:
        -----------
        logger: logging.Logger
            Logger initialized in main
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
        target_sphere_volume = float(target_porosity * domain_volume)
        total_sphere_volume = 0

        # Initialize arrays and spatial data structure
        centers = np.empty((0, dim))
        radii = np.empty(0)
        # centers: list[list[float]] = []
        # radii: list[float] = []

        # Generate candidate radii based on distribution type
        candidate_radii = self._generate_radius_distribution(
            logger, size_distribution, target_sphere_volume
        )

        # Find max possible radius for overlap check
        dist_type = size_distribution["type"]

        if dist_type == "monodisperse":
            max_radius = size_distribution["radius"]
        elif dist_type == "custom":
            max_radius = np.max(size_distribution["radii"])
        else:
            max_radius = size_distribution["max_radius"]

        # Shuffle radii for more diversity. Useless for monodisperse but
        # it's too fast to care about it
        np.random.shuffle(candidate_radii)

        for radius in candidate_radii:
            # Calculate sphere volume
            sphere_volume = (
                (4 / 3) * np.pi * radius**3 if self.is_3d else np.pi * radius**2
            )

            # Check if adding this sphere would exceed target volume
            if total_sphere_volume + sphere_volume > target_sphere_volume:
                if (
                    abs(total_sphere_volume - target_sphere_volume) / domain_volume
                    < 0.005
                ):  # Close enough
                    break
                continue

            # Try to place the sphere using optimized approach
            placed = False
            attempts_left = max_attempts
            consecutive_fails = 0
            max_consecutive_fails = 50

            while not placed and attempts_left > 0:
                # Generate batches of positions for parallel checking
                batch_attempts = min(batch_size, attempts_left)
                attempts_left -= batch_attempts

                # Generate random centers for this batch
                batch_centers = np.random.uniform(
                    low=radius + margin,
                    high=np.array(self.domain_size[:dim]) - (radius + margin),
                    size=(batch_attempts, dim),
                )

                # Check for overlaps
                if len(centers) > 0:
                    distances = np.linalg.norm(
                        batch_centers[:, np.newaxis, :] - centers[np.newaxis, :, :],
                        axis=2,
                    )
                    overlap_mask = np.any(distances < (radius + radii + margin), axis=1)
                else:
                    overlap_mask = np.zeros(batch_attempts, dtype=bool)

                # Find first non-overlapping position
                non_overlap_indices = np.where(~overlap_mask)[0]
                if len(non_overlap_indices) > 0:
                    first_valid_index = non_overlap_indices[0]
                    centers = np.vstack([centers, batch_centers[first_valid_index]])
                    radii = np.append(radii, radius)
                    total_sphere_volume += sphere_volume
                    placed = True

            # If we couldn't place this radius, continue to the next one
            if not placed:
                consecutive_fails += 1
                if consecutive_fails >= max_consecutive_fails:
                    break
                continue

        # Update class attributes
        self.centers = centers
        self.radii = radii
        self.porosity = total_sphere_volume / domain_volume

        #         # Generate random centers for this batch
        #         batch_centers = self._generate_batch_centers(
        #             radius, batch_attempts, margin
        #         )

        #         # Check for overlaps
        #         # Find first non-overlapping position
        #         for position in batch_centers:
        #             # If overlap found, use the next one
        #             overlap = self.check_overlap(
        #                 position, radius, centers, radii, max_radius, margin
        #             )
        #             if overlap:
        #                 continue

        #             # Add the new position
        #             centers.append(position)
        #             radii.append(radius)

        #             total_sphere_volume += sphere_volume
        #             placed = True
        #             break

        #     # If we couldn't place this radius, continue to the next one
        #     if not placed:
        #         continue

        # # Update class attributes
        # self.centers = np.array(centers)
        # self.radii = np.array(radii)
        # self.porosity = total_sphere_volume / domain_volume

        return self.centers, self.radii

    def _generate_radius_distribution(
        self,
        logger: logging.Logger,
        size_distribution: dict,
        target_sphere_volume: float,
    ) -> np.ndarray:
        """
        Generate the radius distribution based on the specified parameters.

        Parameters:
        -----------
        logger: logging.Logger
            Logger initialized in main
        size_distribution: dict
            Dictionary with the parameters of the size distribution.

        target_sphere_volume: float
            Target volume for spheres.

        Returns:
        --------
        numpy.ndarray
            Array of candidate radii.
        """

        candidate_radii: np.ndarray
        dist_type = size_distribution["type"]

        if dist_type == "monodisperse":
            radius = size_distribution["radius"]
            # Estimate number needed with buffer
            num_estimate = (
                int(target_sphere_volume / ((4 / 3) * np.pi * radius**3) * 2)
                if self.is_3d
                else int(target_sphere_volume / (np.pi * radius**2) * 2)
            )
            candidate_radii = np.full(num_estimate, radius)

        elif dist_type == "lognormal":
            mean = size_distribution["mean"]
            sigma = size_distribution["sigma"]
            min_r = size_distribution["min_radius"]
            max_r = size_distribution["max_radius"]

            # Estimate number with buffer
            num_estimate = (
                int(target_sphere_volume / ((4 / 3) * np.pi * mean**3) * 2)
                if self.is_3d
                else int(target_sphere_volume / (np.pi * mean**2) * 2)
            )

            # Generate from lognormal distribution
            sig = sigma
            scale = np.exp(np.log(mean) - sig**2)  # Scale parameter to get desired mean
            candidate_radii = np.atleast_1d(
                stats.lognorm.rvs(sig, scale=scale, size=num_estimate)
            ).astype(float)

            # Filter radii within bounds
            candidate_radii = candidate_radii[
                (candidate_radii >= min_r) & (candidate_radii <= max_r)
            ]

        elif dist_type == "normal":
            mean = size_distribution["mean"]
            sigma = size_distribution["sigma"]
            min_r = size_distribution["min_radius"]
            max_r = size_distribution["max_radius"]

            # Estimate number with buffer
            num_estimate = (
                int(target_sphere_volume / ((4 / 3) * np.pi * mean**3) * 2)
                if self.is_3d
                else int(target_sphere_volume / (np.pi * mean**2) * 2)
            )

            # Generate from truncated normal distribution to avoid negative values
            # normalized bounds
            a = (min_r - mean) / sigma
            b = (max_r - mean) / sigma
            candidate_radii = np.atleast_1d(
                stats.truncnorm.rvs(a, b, loc=mean, scale=sigma, size=num_estimate)
            ).astype(float)

            # Filter radii within bounds

        elif dist_type == "uniform":
            min_r = size_distribution["min_radius"]
            max_r = size_distribution["max_radius"]

            # Estimate number with buffer
            num_estimate = (
                int(target_sphere_volume / ((4 / 3) * np.pi * min_r**3) * 2)
                if self.is_3d
                else int(target_sphere_volume / (np.pi * min_r**2) * 2)
            )

            # Generate from uniform distribution
            # candidate_radii = rng.uniform(min_r, max_r, num_estimate)
            candidate_radii = np.atleast_1d(
                stats.uniform.rvs(loc=min_r, scale=max_r - min_r, size=num_estimate)
            ).astype(float)

        elif dist_type == "custom":
            # Custom radius values and their probabilities
            custom_radii = size_distribution["radii"]
            custom_probs = size_distribution["probabilities"]

            # Estimate number with buffer
            num_estimate = (
                int(
                    target_sphere_volume
                    / ((4 / 3) * np.pi * min(custom_radii) ** 3)
                    * 2
                )
                if self.is_3d
                else int(target_sphere_volume / (np.pi * min(custom_radii) ** 2) * 2)
            )

            # Generate from custom distribution
            candidate_radii = np.random.choice(
                custom_radii, size=num_estimate, p=custom_probs
            )

        else:
            logger.error(f"Unkown packing distribution type : {dist_type}")
            raise ValueError(
                f"Unknown distribution type: {dist_type}. Use 'monodisperse', 'lognormal', 'normal', 'uniform', or 'custom'."
            )

        return candidate_radii

    def _generate_batch_centers(
        self, radius: float, batch_size: int, margin: float
    ) -> np.ndarray:
        """
        Generate batch of random sphere centers

        Parameters:
        -----------
        radius : float
            Radius of spheres to place
        batch_size : int
            Number of center positions to generate
        margin : float
            Safety margin from domain edges

        Returns:
        --------
        np.ndarray
            Batch of randomly generated center positions
        """
        domain_size_array = np.array(self.domain_size)
        return np.random.uniform(
            low=radius + margin,
            high=domain_size_array - (radius + margin),
            size=(batch_size, len(domain_size_array)),
        )

    @staticmethod
    def check_overlap(
        position: np.ndarray,
        radius: float,
        centers: list[list[float]],
        radii: list[float],
        max_radius: float,
        margin: float,
    ) -> bool:
        """
        Overlap check of spheres

        Parameters:
        -----------
        position: np.ndarray
            Center position of the sphere to check
        radius: float
            Radius of the sphere to check
        centers: list[list[float]]
            List of existing center positions
        radii: list[float]
            List of existing sphere radii
        max_radius: float
            Maximum radius of the distribution
        margin: float
            Extra margin to prevent touching

        Returns:
        --------
        bool
            Whether the new sphere overlaps with existing spheres
        """

        # Convert to numpy arrays if they're lists
        if (
            isinstance(centers, list)
            or isinstance(radii, list)
            or isinstance(position, list)
        ):
            position_array = np.array(position)
            centers_array = (
                np.array(centers) if centers else np.empty((0, len(position)))
            )
            radii_array = np.array(radii) if radii else np.empty(0)
        else:
            centers_array = centers
            radii_array = radii

        # Handle empty centers case
        if len(centers_array) == 0:
            return False

        # Compute distances to all existing centers
        distances = np.linalg.norm(centers_array - position_array, axis=1)

        # Check overlap condition
        overlap_mask = distances < (radius + radii_array + margin)
        return bool(np.any(overlap_mask))

    def assign_material_and_zone(
        self,
        grid: np.ndarray,
        resolution: tuple[int, int] | tuple[int, int, int],
        *args,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Assign material and zone information to each point in the grid.

        Parameters:
        -----------
        grid : numpy.ndarray
            Array of points in the domain.

        resolution : tuple[int, int] | tuple[int, int, int]
            Number of points in each dimension.

        (Optional) logger: logging.Logger
            Logger initialized in main

        Returns:
        --------
        material_data: numpy.ndarray
            Material ID for each grid point (1=matrix, 2=pore).

        zone_data: numpy.ndarray
            Zone ID for each grid point (1=matrix, 2=pore).
        """

        logger = None
        for arg in args:
            if isinstance(arg, logging.Logger):
                logger = arg
            break

        if self.centers is None or self.radii is None:
            if logger is not None:
                logger.error("Can't assign material and zone if no packing")
            raise ValueError("Sphere packing not generated yet.")

        # Initialize arrays
        material_data_ = np.ones(len(grid), dtype=int)  # Matrix by default
        zone_data_ = np.ones(len(grid), dtype=int)  # Matrix by default

        # Find grid points inside each sphere
        for i, center in enumerate(self.centers):
            # Find grid points inside the sphere
            dist = np.linalg.norm(grid - center, axis=1)
            inside = dist < self.radii[i]

            # Update material and zone data
            material_data_[inside] = 2  # Pore = 1
            zone_data_[inside] = 1  # Unique ID per sphere

        # Reshape to match the grid resolution
        reshaped_material = material_data_.reshape(
            resolution, order="F"
        )  # type : ignore
        reshaped_zone = zone_data_.reshape(resolution, order="F")  # type : ignore

        material_data = reshaped_material
        zone_data = reshaped_zone

        return material_data, zone_data

    def visualize(self) -> dict:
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
        dict: dict
            Necessary data for visualization
        """
        # This is a placeholder that will be implemented in visualization/visualizer.py
        # We'll just return the necessary data for visualization
        return {
            "centers": self.centers,
            "radii": self.radii,
            "domain_size": self.domain_size,
            "is_3d": self.is_3d,
            "porosity": self.porosity,
        }

    # def _relax_packing(
    #     self,
    #     centers: list[list[float]],
    #     radii: list[float],
    #     kd_radius: float,
    #     margin: float,
    #     dim: int,
    #     move_factor: float,
    #     iterations=3,
    # ) -> tuple[list[list[float]], list[float]]:
    #     """
    #     Apply relaxation to improve sphere packing.

    #     Parameters:
    #     -----------
    #     centers: list[list[float]]
    #         Array of sphere centers.

    #     radii: list[float]
    #         Array of sphere radii.

    #     kd_radius: float
    #         Radius of the KDTree ball.

    #     margin: float
    #         Safety margin.

    #     dim: int
    #         Dimension of the problem.

    #     move_factor: float
    #         'Rigidity' of the spring, how much to move spheres.

    #     iterations: int
    #         Number of relaxation iterations. 3 by default.

    #     Returns:
    #     --------
    #     Updated centers and radii.
    #     """

    #     centers_array = np.array(centers)
    #     radii_array = np.array(radii)

    #     for _ in range(iterations):
    #         tree = KDTree(centers_array)

    #         # For each sphere, find overlaps and calculate repulsion forces
    #         new_centers = centers_array.copy()

    #         for i, (center, radius) in enumerate(zip(centers_array, radii_array)):
    #             # Get all potential overlaps
    #             query_radius = radius + kd_radius + margin
    #             indices = tree.query_ball_point(center, query_radius)

    #             # Remove self from indices
    #             indices = [idx for idx in indices if idx != i]

    #             if not indices:
    #                 continue

    #             # Calculate repulsion forces
    #             forces = np.zeros(dim)
    #             for idx in indices:
    #                 other_center = centers_array[idx]
    #                 other_radius = radii_array[idx]

    #                 # Vector from other sphere to this one
    #                 direction = center - other_center
    #                 distance = np.linalg.norm(direction)

    #                 # Check for overlap
    #                 min_distance = radius + other_radius + margin
    #                 if distance < min_distance:
    #                     # Normalize direction and calculate force
    #                     if distance > 0:  # Avoid division by zero
    #                         direction = direction / distance
    #                     else:
    #                         # If centers are identical, move in random direction
    #                         direction = np.random.uniform(-1, 1, dim)
    #                         direction = direction / np.linalg.norm(direction)

    #                     # Force proportional to overlap
    #                     force = direction * (min_distance - distance) * move_factor
    #                     forces += force

    #             # Apply forces to move sphere
    #             new_position = center + forces

    #             # Keep within bounds
    #             for j in range(dim):
    #                 new_position[j] = max(
    #                     radius + margin,
    #                     min(self.domain_size[j] - (radius + margin), new_position[j]),
    #                 )

    #             new_centers[i] = new_position

    #         # Update centers
    #         centers_array = new_centers

    #         centers = list(centers_array)
    #         radii = list(radii_array)

    #     return centers, radii
