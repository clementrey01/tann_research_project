"""
=============================================================================================================
VTK EXPORTER
=============================================================================================================
Description:
------------
This module contains the class for exporting microstructures to VTK format.
"""

# ------------------------------------------------------------------------------------------------------------
# 1. IMPORT LIBRARIES
# ------------------------------------------------------------------------------------------------------------

import os
import numpy as np
import logging

# ------------------------------------------------------------------------------------------------------------
# 2. VTK EXPORTER CLASS
# ------------------------------------------------------------------------------------------------------------

class VTKexporter:
    """
    Class for exporting microstructures data to VTK format.
    """

    # ------------------------------------------------------------------------------------------------------------
    # 2.1 EXPORT VTK STRUCTURED
    # ------------------------------------------------------------------------------------------------------------

    @staticmethod
    def export_vtk_structured(filename, directory, grid, material_data, zone_data, resolution):
        """
        Export structured grid to VTK format.
        
        Parameters:
        -----------
        filename : str
            Name of the output file, without extension.
        directory: str
            Name of the output directory
        grid : numpy.ndarray
            Array of points in the domain.
        material_data : numpy.ndarray
            Material ID for each grid point (0=matrix, 1=pore).
        zone_data : numpy.ndarray
            Zone ID for each grid point (0=matrix, >0=specific pore ID).
        resolution : list
            Number of points in each dimension.

        Returns:
        --------
        None
        """
        
        # Export material ID data
        material_filename = os.path.join(directory, filename + '_materialID.vtk')
        VTKexporter._export_vtk_field(material_filename, grid, material_data, "materialID", resolution)

        # Export zone ID data
        zone_filename = os.path.join(directory, filename + '_zoneID.vtk')
        VTKexporter._export_vtk_field(zone_filename, grid, zone_data, "zoneID", resolution)

        logging.info(f'Successfully exported VTK files to {filename}.')
    
    # ------------------------------------------------------------------------------------------------------------
    # 2.2 EXPORT VTK FIELD
    # ------------------------------------------------------------------------------------------------------------

    @staticmethod
    def _export_vtk_field(filename, grid, field_data, field_name, resolution):
        """
        Export a single scalar field to VTK format.
        
        Parameters:
        -----------
        filename : str
            Name of the output file, with extension.
        grid : numpy.ndarray
            Array of points in the domain.
        field_data : numpy.ndarray
            Field data to be exported.
        field_name : str
            Name of the field.
        resolution : list
            Number of points in each dimension.

        Returns:
        --------
        None
        """
        # Determine if the field is 2D or 3D
        is_3d = len(resolution) == 3

        if is_3d:
            nx, ny, nz = resolution
        else:
            nx, ny = resolution
            nz = 1

        # Calculate spacing
        if is_3d:
            # Find extents
            x_min, y_min, z_min = grid.min(axis=0)
            x_max, y_max, z_max = grid.max(axis=0)
            
            # Calculate grid spacing
            dx = (x_max - x_min) / (nx - 1) if nx > 1 else 1
            dy = (y_max - y_min) / (ny - 1) if ny > 1 else 1
            dz = (z_max - z_min) / (nz - 1) if nz > 1 else 1
        else:
            # Find extents
            x_min, y_min = grid.min(axis=0)
            x_max, y_max = grid.max(axis=0)
            
            # Calculate grid spacing
            dx = (x_max - x_min) / (nx - 1) if nx > 1 else 1
            dy = (y_max - y_min) / (ny - 1) if ny > 1 else 1
            dz = 1  # Default z spacing for 2D
            z_min = 0  # Default z position for 2D

        # Total number of points
        npoin = nx * ny * nz

        # Open file
        with open(filename, 'w') as f:
            # Write header
            f.write('# vtk DataFile Version 3.0\n')
            f.write(f'VTK structured grid for {field_name}\n')
            f.write('ASCII\n')
            
            # Use STRUCTURED_GRID format like in the working example
            f.write('DATASET STRUCTURED_GRID\n')
            f.write(f'DIMENSIONS {nx} {ny} {nz}\n')
            f.write(f'POINTS {npoin} float\n')
            
            # Write grid points
            if is_3d:
                # Recreate the grid points explicitly
                for i in range(nx):
                    for j in range(ny):
                        for k in range(nz):
                            x = x_min + i * dx
                            y = y_min + j * dy
                            z = z_min + k * dz
                            f.write(f'{x} {y} {z}\n')
            else:
                # Recreate the grid points explicitly (2D case)
                for i in range(nx):
                    for j in range(ny):
                        x = x_min + i * dx
                        y = y_min + j * dy
                        z = z_min  # Fixed z for 2D
                        f.write(f'{x} {y} {z}\n')
            
            # Write field data
            f.write(f'POINT_DATA {npoin}\n')
            f.write(f'SCALARS {field_name} int 1\n')
            f.write('LOOKUP_TABLE default\n')

            # Write data values in the correct order
            if is_3d:
                # Reshape field_data if needed
                if field_data.ndim == 1:
                    # Assuming field_data is flattened in the correct order
                    for value in field_data:
                        f.write(f'{int(value)}\n')
                else:
                    # Assuming field_data is 3D array
                    for i in range(nx):
                        for j in range(ny):
                            for k in range(nz):
                                try:
                                    value = field_data[i, j, k]
                                except IndexError:
                                    # If the data is not in the expected shape, try flattened access
                                    idx = i * ny * nz + j * nz + k
                                    if idx < len(field_data):
                                        value = field_data[idx]
                                    else:
                                        value = 0  # Default value
                                f.write(f'{int(value)}\n')
            else:
                # Handle 2D data
                if field_data.ndim == 1:
                    # Assuming field_data is flattened in the correct order
                    for value in field_data:
                        f.write(f'{int(value)}\n')
                else:
                    # Assuming field_data is 2D array
                    for i in range(nx):
                        for j in range(ny):
                            try:
                                value = field_data[i, j]
                            except IndexError:
                                # If the data is not in the expected shape, try flattened access
                                idx = i * ny + j
                                if idx < len(field_data):
                                    value = field_data[idx]
                                else:
                                    value = 0  # Default value
                            f.write(f'{int(value)}\n')