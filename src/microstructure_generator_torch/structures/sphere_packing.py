"""
========================================================================================================================
SPHERE PACKING GENERATOR
========================================================================================================================
Description:
------------
This module contains the SpherePacking class, which generates random sphere packings with various size distributions.
"""

import torch
import logging
from typing import Optional, Union, Tuple
from .base_structure import BaseStructure


class SpherePacking(BaseStructure):
    """
    Sphere packing for microstructure generator.

    Generates random sphere packings with various size distributions.
    """

    def __init__(
        self,
        domain_size: Union[Tuple[float, float], Tuple[float, float, float]],
        is_3d: bool,
        device: Optional[torch.device] = None,
    ) -> None:
        """
        Initialize the sphere packing generator.

        Parameters:
        -----------
        domain_size : Union[Tuple[float, float], Tuple[float, float, float]]
            Size of the domain in the x, y, and optionally z directions.
        is_3d : bool
            Flag to indicate if the microstructure is 3D.
        device : Optional[torch.device]
            Indicate if CPU or GPU is used. Should be automatically detected.
        """
        super().__init__(domain_size, is_3d, device)
        self.centers: Optional[torch.Tensor] = None
        self.radii: Optional[torch.Tensor] = None
        self.porosity: Optional[float] = None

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
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Generate a sphere packing with RSA algorithm and GPU acceleration.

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
        centers : torch.Tensor
            Tensor of sphere centers.
        radii : torch.Tensor
            Tensor of sphere radii.
        """
        # Calculate target volume
        dim = 3 if self.is_3d else 2
        domain_volume = torch.prod(self.domain_size[:dim])
        target_sphere_volume = target_porosity * domain_volume

        # Generate candidate radii based on distribution type
        candidate_radii = self._generate_radius_distribution(
            logger, size_distribution, target_sphere_volume
        )

        # Shuffle radii for more diversity. Useless for monodisperse but
        # it's too fast to care about it
        candidate_radii = candidate_radii[torch.randperm(len(candidate_radii))]

        # Prepare for sphere placement
        total_sphere_volume = torch.tensor(0.0, device=self.device)
        max_centers = candidate_radii.numel()
        centers_tensor = torch.empty((max_centers, dim), device=self.device)
        radii_tensor = torch.empty(max_centers, device=self.device)
        num_centers = 0

        # Find max possible radius for overlap check
        dist_type = size_distribution["type"]

        if dist_type == "monodisperse":
            max_radius = size_distribution["radius"]
        elif dist_type == "custom":
            max_radius = torch.tensor(size_distribution["radii"]).max()
        else:
            max_radius = size_distribution["max_radius"]
        max_radius = torch.tensor(max_radius, device=self.device)

        # Vectorized sphere placement
        sphere_volumes = (
            (4 / 3) * torch.pi * candidate_radii**3
            if self.is_3d
            else torch.pi * candidate_radii**2
        )

        # Vectorize the attempts and checks for each radius
        for radius, sphere_volume in zip(candidate_radii, sphere_volumes):
            placed = False
            if total_sphere_volume + sphere_volume > target_sphere_volume:
                # Skip this radius if adding it exceeds the target volume
                if (
                    torch.abs(total_sphere_volume - target_sphere_volume)
                    / domain_volume
                    < 0.005
                ):
                    break
                continue

            attempts = 0
            consecutive_fails = 0
            max_consecutive_fails = 50

            while attempts < max_attempts:
                # Generate batches of candidate centers
                batch_centers = self._generate_batch_centers(radius, batch_size, margin)
                # Vectorized overlap check for batch_centers
                if num_centers > 0:
                    # Compute pairwise distances between new batch_centers and existing centers
                    dist_matrix = torch.linalg.vector_norm(
                        batch_centers.unsqueeze(1) - centers_tensor[:num_centers],
                        ord=2,
                        dim=2,
                    )
                    overlap_mask = dist_matrix < (
                        radius + radii_tensor[:num_centers] + margin
                    )

                    # Find valid centers (those that do not overlap)
                    valid_centers_mask = ~overlap_mask.any(dim=1)

                    valid_centers = batch_centers[valid_centers_mask]

                    if valid_centers.numel() > 0:
                        # Pick the first valid center
                        chosen_center = valid_centers[0]
                        centers_tensor[num_centers] = chosen_center
                        radii_tensor[num_centers] = radius
                        num_centers += 1
                        total_sphere_volume += sphere_volume
                        placed = True

                        break

                else:
                    # If there are no existing centers, simply place the first batch center
                    centers_tensor[num_centers] = batch_centers[0]
                    radii_tensor[num_centers] = radius
                    num_centers += 1
                    total_sphere_volume += sphere_volume
                    placed = True

                    break

                # If no valid centers found, increment attempts
                if not placed:
                    attempts += 1
                    consecutive_fails += 1
                    if consecutive_fails >= max_consecutive_fails:
                        break

            # Break if we reach maximum consecutive fails for this radius
            if consecutive_fails >= max_consecutive_fails:
                break

        # Convert to tensors and compute porosity
        self.centers = centers_tensor[:num_centers] if num_centers > 0 else None
        self.radii = radii_tensor[:num_centers] if num_centers > 0 else None
        self.porosity = (
            total_sphere_volume.item() / domain_volume.item()
            if total_sphere_volume is not None
            else None
        )

        return self.centers, self.radii

    def _generate_radius_distribution(
        self,
        logger: logging.Logger,
        size_distribution: dict,
        target_sphere_volume: float,
    ) -> torch.Tensor:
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
        torch.Tensor
            Tensor of candidate radii.
        """

        dist_type = size_distribution["type"]

        if dist_type == "monodisperse":
            radius = size_distribution["radius"]
            # Estimate number needed with buffer
            num_estimate = (
                int(target_sphere_volume / ((4 / 3) * torch.pi * radius**3))
                if self.is_3d
                else int(target_sphere_volume / (torch.pi * radius**2))
            )
            candidate_radii = torch.full((num_estimate,), radius, device=self.device)

        elif dist_type == "lognormal":
            mean = size_distribution["mean"]
            sigma = size_distribution["sigma"]
            min_r = size_distribution["min_radius"]
            max_r = size_distribution["max_radius"]

            # Estimate number with buffer
            num_estimate = (
                int(target_sphere_volume / ((4 / 3) * torch.pi * mean**3) * 1.25)
                if self.is_3d
                else int(target_sphere_volume / (torch.pi * mean**2) * 1.25)
            )

            # Generate from lognormal distribution
            phi = torch.sqrt(torch.tensor(sigma**2) + torch.tensor(mean**2))
            mu = torch.log(torch.tensor(mean**2) / phi)
            sig = torch.sqrt(torch.log(phi**2 / torch.tensor(mean**2)))
            candidate_radii = (
                torch.distributions.LogNormal(mu, sig)
                .sample((num_estimate,))
                .to(self.device)
            )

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
                int(target_sphere_volume / ((4 / 3) * torch.pi * mean**3) * 1.25)
                if self.is_3d
                else int(target_sphere_volume / (torch.pi * mean**2) * 1.25)
            )

            # Generate from truncated normal distribution to avoid negative values
            # normalized bounds
            candidate_radii = torch.empty(0, device=self.device)

            while candidate_radii.numel() < num_estimate:
                batch = (
                    torch.distributions.Normal(mean, sigma)
                    .sample((num_estimate,))
                    .to(self.device)
                )
                valid = batch[(batch >= min_r) & (batch <= max_r)]
                candidate_radii = torch.cat((candidate_radii, valid), dim=0)
            candidate_radii = candidate_radii[:num_estimate]

        elif dist_type == "uniform":
            min_r = size_distribution["min_radius"]
            max_r = size_distribution["max_radius"]

            # Estimate number with buffer
            num_estimate = (
                int(target_sphere_volume / ((4 / 3) * torch.pi * min_r**3) * 1.25)
                if self.is_3d
                else int(target_sphere_volume / (torch.pi * min_r**2) * 1.25)
            )

            # Generate from uniform distribution
            # candidate_radii = rng.uniform(min_r, max_r, num_estimate)
            candidate_radii = (
                torch.distributions.Uniform(min_r, max_r)
                .sample((num_estimate,))
                .to(self.device)
            )

        elif dist_type == "custom":
            # Custom radius values and their probabilities
            custom_radii = torch.tensor(size_distribution["radii"], device=self.device)
            custom_probs = torch.tensor(
                size_distribution["probabilities"], device=self.device
            )

            # Normalize probabilities to sum to 1 (just in case they don't already)
            custom_probs /= custom_probs.sum()

            # Estimate number with buffer
            num_estimate = (
                int(
                    target_sphere_volume
                    / ((4 / 3) * torch.pi * custom_radii.min() ** 3)
                    * 1.25
                )
                if self.is_3d
                else int(
                    target_sphere_volume / (torch.pi * custom_radii.min() ** 2) * 1.25
                )
            )

            # Generate indices from custom distribution
            indices = torch.multinomial(custom_probs, num_estimate, replacement=True)

            # Sample corresponding radii using the indices
            candidate_radii = custom_radii[indices]

        else:
            logger.error(f"Unkown packing distribution type : {dist_type}")
            raise ValueError(
                f"Unknown distribution type: {dist_type}. Use 'monodisperse', 'lognormal', 'normal', 'uniform', or 'custom'."
            )

        return candidate_radii

    def _generate_batch_centers(
        self,
        radius: torch.Tensor,
        batch_size: int,
        margin: float,
    ) -> torch.Tensor:
        """
        Generate batch of random sphere centers. Optimized with radius

        Parameters:
        -----------
        radius : torch.Tensor
            Radius of spheres to place
        batch_size : int
            Number of center positions to generate
        margin : float
            Safety margin from domain edges

        Returns:
        --------
        torch.Tensor
            Batch of randomly generated center positions
        """
        dim = 3 if self.is_3d else 2
        size_factor = int(1e-3 / (float(radius) ** dim))
        batch_size_factor = max(batch_size * size_factor, 100)
        batch_size_factor_2 = min(batch_size_factor, 5000)
        return torch.rand(
            (batch_size_factor_2, len(self.domain_size)), dtype=torch.float32
        ) * (self.domain_size - 2 * (radius + margin)) + (radius + margin)

    def check_overlap(
        self,
        position: torch.Tensor,
        radius: float,
        centers: torch.Tensor,
        radii: torch.Tensor,
        margin: float,
    ) -> bool:
        """
        Check if a new sphere overlaps with existing spheres.

        Parameters:
        -----------
        position : torch.Tensor
            Center of the new sphere
        radius : float
            Radius of the new sphere
        centers : torch.Tensor
            Tensor of existing sphere centers
        radii : torch.Tensor
            Tensor of existing sphere radii
        margin : float
            Margin between spheres

        Returns:
        --------
        bool
            True if overlap exists, False otherwise
        """
        # Handle empty centers case
        if centers.numel() == 0:
            return False

        # Compute distances to all existing centers
        distances = torch.norm(centers - position, dim=1)

        # Check overlap condition
        overlap_mask = distances < (radius + radii + margin)
        return torch.any(overlap_mask).item()

    def assign_material_and_zone(
        self,
        grid: torch.Tensor,
        resolution: Union[Tuple[int, int], Tuple[int, int, int]],
        *args,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Assign material and zone information to each point in the grid.

        Parameters:
        -----------
        grid : torch.Tensor
            Tensor of points in the domain.

        resolution : Union[Tuple[int, int], Tuple[int, int, int]]
            Number of points in each dimension.

        (Optional) logger: logging.Logger
            Logger initialized in main

        Returns:
        --------
        material_data: torch.Tensor
            Material ID for each grid point (1=matrix, 2=pore).

        zone_data: torch.Tensor
            Zone ID for each grid point (now, 1 everywhere).
        """
        # Vectorized material and zone assignment
        if self.centers is None or self.radii is None:
            raise ValueError("Sphere packing not generated yet.")

        # Compute distances between grid points and sphere centers
        distances = torch.norm(grid.unsqueeze(1) - self.centers.unsqueeze(0), dim=2)

        # Create masks for spheres
        inside_masks = distances < self.radii

        # Initialize material and zone data
        material_data = torch.ones(len(grid), dtype=torch.int32, device=self.device)
        zone_data = torch.ones(len(grid), dtype=torch.int32, device=self.device)

        # Assign materials and zones
        for i in range(len(self.centers)):
            inside = inside_masks[:, i]
            material_data[inside] = 2  # Pore
            # zone_data[inside] = i + 1  # only one zone now

        # Reshape to original grid resolution
        material_data = material_data.reshape(resolution)
        zone_data = zone_data.reshape(resolution)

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
            "centers": self.centers.cpu().numpy() if self.centers is not None else None,
            "radii": self.radii.cpu().numpy() if self.radii is not None else None,
            "domain_size": self.domain_size.cpu().numpy()
            if isinstance(self.domain_size, torch.Tensor)
            else self.domain_size,
            "is_3d": self.is_3d,
            "porosity": self.porosity,
        }
