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
    def export_vtk_structured(filename, directory_path, grid, material_data, zone_data, resolution):
        """
        Export structured grid to VTK format.
        
        Parameters:
        -----------
        filename : str
            Name of the output file, without extension.
        directory_path : str
            Path to the directory where the file will be saved.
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

        # Create directory if it does not exist
        full_path = os.path.join(directory_path, filename)
        os.makedirs(full_path, exist_ok=True)
        
        # Export material ID data
        material_filename = os.path.join(full_path, filename + '_materialID.vtk')
        VTKexporter._export_vtk_field(material_filename, grid, material_data, "materialID", resolution)

        # Export zone ID data
        zone_filename = os.path.join(full_path, filename + '_zoneID.vtk')
        VTKexporter._export_vtk_field(zone_filename, grid, zone_data, "zoneID", resolution)

        logging.info(f'Successfully exported VTK files to {directory_path}.')
    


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
            Name of the output file, without extension.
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

        # Determine if the field is 2D or 3D and fix resolution
        is_3d = grid.shape[1] == 3

        if is_3d :
            nx, ny, nz = resolution
        else:
            nx, ny = resolution
            nz = 1
        
        # Open file
        with open(filename, 'w') as f:

            # Write header
            f.write('# vtk DataFile Version 3.0\n')
            f.write(f'VTK structured grid for {field_name}\n')
            f.write('ASCII\n')
            f.write('DATASET STRUCTURED_POINTS\n')
            f.write(f'DIMENSIONS {nx} {ny} {nz}\n')
            
            # Calculate origin and spacing
            if is_3d:
                x_min, y_min, z_min = grid.min(axis=0)
                x_max, y_max, z_max = grid.max(axis=0)

            else:
                x_min, y_min = grid.min(axis=0)
                x_max, y_max = grid.max(axis=0)
                z_min = 0
                z_max = 0
            
            x_spacing = (x_max - x_min) / (nx - 1) if nx > 1 else 1
            y_spacing = (y_max - y_min) / (ny - 1) if ny > 1 else 1
            z_spacing = (z_max - z_min) / (nz - 1) if nz > 1 else 1

            f.write(f'ORIGIN {x_min} {y_min} {z_min}\n')
            f.write(f'SPACING {x_spacing} {y_spacing} {z_spacing}\n')

            # Write field data
            f.write(f'POINT_DATA {nx * ny * nz}\n')
            f.write(f'SCALARS {field_name} int 1\n')
            f.write('LOOKUP_TABLE default\n')

            # Write data values
            for value in field_data:
                f.write(f'{int(value)}\n')