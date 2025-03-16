
"""
=============================================================================================================
STRUCTURES GENERATOR
=============================================================================================================
Description:
------------
This module contains the abstract base class for all microstructure generators. All microstructure generators
should inherit from this class.
"""


# ------------------------------------------------------------------------------------------------------------
# 1. IMPORT LIBRARIES
# ------------------------------------------------------------------------------------------------------------

import numpy as np
import logging
from abc import ABC, abstractmethod



# ------------------------------------------------------------------------------------------------------------
# 2. BASE STRUCTURE CLASS
# ------------------------------------------------------------------------------------------------------------

class BaseStructure(ABC):
    """
    Abstract base class for all microstructure generators.
    
    This class defines the structure and all functionalities common for 
    all microstructure generators. All microstructure generators should
    inherit from this class.
    """

    def __init__(self, domain_size=[1.0, 1.0, 1.0], is_3d=True):
        """
        Initialize the microstructure generator.
        
        Parameters:
        -----------
        domain_size : list or tuple
            Size of the domain in the x, y, and z directions.
        is_3d : bool
            Flag to indicate if the microstructure is 3D.
        """
        
        # Initialize domain size
        self.is_3d = is_3d
        if is_3d:
            self.domain_size = domain_size
        else:
            self.domain_size = domain_size[:2]

        self.porosity = None # By default, no porosity



    # ------------------------------------------------------------------------------------------------------------
    # 2.1 GENERATE MICROSTRUCTURE
    # ------------------------------------------------------------------------------------------------------------

    @abstractmethod
    def generate(self, **kwargs):
        """
        Generate the microstructure.
        
        This method should be implemented by all subclasses.

        Returns:
        --------
        bool
            Success of the generation process.
        """
        return True



    # ------------------------------------------------------------------------------------------------------------
    # 2.2 CREATE VOXEL GRID
    # ------------------------------------------------------------------------------------------------------------

    def create_voxel_grid(self, resolution):
        """
        Create a regular grid of points within the domain.
        
        Parameters:
        -----------
        resolution : list
            Number of points in each dimension.
        
        Returns:
        --------
        grid: numpy.ndarray
            Array of points in the domain.
        """

        # Create a 2D or 3D grid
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
    


    # ------------------------------------------------------------------------------------------------------------
    # 2.3 ASSIGN MATERIAL AND ZONE
    # ------------------------------------------------------------------------------------------------------------

    @abstractmethod
    def assign_material_and_zone(self, grid):
        """
        Assign material and zone information to each point in the grid.
        
        Parameters:
        -----------
        grid : numpy.ndarray
            Array of points in the domain.
        
        Returns:
        --------
        material_data: numpy.ndarray
            Material ID for each grid point (0=matrix, 1=pore).
        zone_data: numpy.ndarray
            Zone ID for each grid point (0=matrix, >0=specific pore ID).
        """
        return np.array([]), np.array([])

    

    # ------------------------------------------------------------------------------------------------------------
    # 2.4 VISUALIZE MICROSTRUCTURE
    # ------------------------------------------------------------------------------------------------

    @abstractmethod
    def visualize(self, show_domain=True, figsize=(10, 8)):
        """
        Visualize the generated microstructure.
        
        This method must be implemented by all subclasses.
        """
        return {}