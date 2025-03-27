"""
=============================================================================================================
STRUCTURES GENERATOR
=============================================================================================================
Description:
------------
This module contains the abstract base class for all microstructure generators. All microstructure generators
should inherit from this class.
"""

import torch
from abc import ABC, abstractmethod
from typing import Generic, Optional, Union, Tuple, TypeVar

T = TypeVar("T", bound=torch.Tensor)


class BaseStructure(ABC, Generic[T]):
    """
    Abstract base class for all microstructure generators.

    This class defines the structure and all functionalities common for
    all microstructure generators. All microstructure generators should
    inherit from this class.
    """

    def __init__(
        self,
        domain_size: Union[Tuple[float, float], Tuple[float, float, float]],
        is_3d: bool,
        device: Optional[torch.device] = None,
    ) -> None:
        """
        Initialize the microstructure generator.

        Parameters:
        -----------
        domain_size : Union[Tuple[float, float], Tuple[float, float, float]]
            Size of the domain in the x, y, and optionally z directions.

        is_3d : bool
            Flag to indicate if the microstructure is 3D.
        device : Optional[torch.device]
            Indicate if CPU or GPU is used. Should be automatically detected.
        """

        # Initialize base parameters
        self.is_3d = is_3d
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        if is_3d:
            self.domain_size = torch.tensor(
                domain_size, dtype=torch.float32, device=self.device
            )
        else:
            self.domain_size = torch.tensor(
                domain_size[:2], dtype=torch.float32, device=self.device
            )

    @abstractmethod
    def generate(self, **kwargs) -> bool:
        """
        Generate the microstructure.

        This method should be implemented by all subclasses.
        Necessary parameters can be found in README and in example parameter files.
        """
        pass

    def create_voxel_grid(
        self,
        resolution: Union[Tuple[int, int], Tuple[int, int, int]],
    ) -> torch.Tensor:
        """
        Create a regular grid of points within the domain.

        Parameters:
        -----------
        resolution : Union[Tuple[int, int], Tuple[int, int, int]]
            Number of points in each dimension.

        Returns:
        --------
        grid: torch.Tensor
            Tensor of points in the domain.
        """

        # Create a 2D or 3D grid
        if self.is_3d:
            if len(self.domain_size) != 3:
                raise ValueError("domain_size must have three elements for 3D.")
            if len(resolution) != 3:
                raise ValueError("resolution must have three elements for 3D.")

            grid = (
                torch.stack(
                    torch.meshgrid(
                        torch.linspace(
                            0, self.domain_size[0], resolution[0], device=self.device
                        ),
                        torch.linspace(
                            0, self.domain_size[1], resolution[1], device=self.device
                        ),
                        torch.linspace(
                            0, self.domain_size[2], resolution[2], device=self.device
                        ),
                        indexing="ij",
                    )
                )
                .transpose(0, 1)
                .reshape(-1, 3)
            )

        else:
            if len(self.domain_size) != 2:
                raise ValueError("domain_size must have two elements for 2D.")
            if len(resolution) != 2:
                raise ValueError("resolution must have two elements for 2D.")

            grid = (
                torch.stack(
                    torch.meshgrid(
                        torch.linspace(
                            0, self.domain_size[0], resolution[0], device=self.device
                        ),
                        torch.linspace(
                            0, self.domain_size[1], resolution[1], device=self.device
                        ),
                        indexing="ij",
                    )
                )
                .transpose(0, 1)
                .reshape(-1, 2)
            )

        return grid

    @abstractmethod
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
            Zone ID for each grid point (1=matrix, 2=pore).
        """
        pass

    @abstractmethod
    def visualize(self) -> dict:
        """
        Visualize the generated microstructure.

        This method must be implemented by all subclasses.
        """
        pass
