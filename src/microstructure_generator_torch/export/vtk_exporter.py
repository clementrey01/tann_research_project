"""
=============================================================================================================
VTK EXPORTER
=============================================================================================================
Description:
------------
This module contains the class for exporting microstructures to VTK format.
"""

import os
import logging
import struct
import torch
from typing import Tuple, Union


class VTKexporter:
    """
    Class for exporting microstructures data to VTK format.
    """

    @staticmethod
    def export_vtk_structured(
        logger: logging.Logger,
        filename: str,
        directory: str,
        material_data: torch.Tensor,
        zone_data: torch.Tensor,
        resolution: Union[Tuple[int, int], Tuple[int, int, int]],
    ) -> Tuple[str, str]:
        """
        Export structured grid to VTK format.

        Parameters:
        -----------
        filename : str
            Name of the output file, without extension.
        directory: str
            Name of the output directory
        material_data : torch.Tensor
            Material ID for each grid point (1=matrix, 2=pore).
        zone_data : torch.Tensor
            Zone ID for each grid point (1 everywhere).
        resolution : Union[Tuple[int, int], Tuple[int, int, int]]
            Number of points in each dimension.

        Returns:
        --------
        Tuple[str, str]
        """

        # Export material ID data
        material_filename = os.path.join(directory, "materialID.vtk")
        VTKexporter._export_vtk_amitex(
            logger, material_filename, material_data, "materialID", resolution
        )

        # Export zone ID data
        zone_filename = os.path.join(directory, "zoneID.vtk")
        VTKexporter._export_vtk_amitex(
            logger, zone_filename, zone_data, "zoneID", resolution
        )

        return material_filename, zone_filename

    @staticmethod
    def _export_vtk_amitex(
        logger: logging.Logger,
        filename: str,
        field_data: torch.Tensor,
        field_name: str,
        resolution: Union[Tuple[int, int], Tuple[int, int, int]],
        origin=(0.0, 0.0, 0.0),
        spacing=(1.0, 1.0, 1.0),
        data_type="unsigned_short",
    ) -> None:
        """
        Export VTK file for AMITEX_FFTP
                Parameters:
        -----------
        filename : str
            Name of the output file, with extension.
        field_data : torch.Tensor
            Field data to be exported.
        field_name : str
            Name of the field.
        resolution : Union[Tuple[int, int], Tuple[int, int, int]]
            Number of points in each dimension.
        origin : tuple[float, float, float]
            Origin of the structure. By default, (0.0, 0.0, 0.0).
        spacing: tuple[float, float, float]
            Spacing between voxels. By default, (1.0, 1.0, 1.0)
        data_type: str
            Type of the encoded data. By default, unsigned_short.

        Returns:
        --------
        None
        """
        # Setup logger if not provided
        logger = logger or logging.getLogger(__name__)

        # Validate that material or zone IDs are properly numbered (consecutive with no gaps)
        if field_name.lower() == "materialid":
            # Convert to NumPy for easier manipulation if needed
            unique_ids = torch.unique(field_data[field_data != 0])

            # Check if IDs are consecutive
            expected_ids = torch.arange(
                1, len(unique_ids) + 1, device=unique_ids.device
            )

            if not torch.equal(unique_ids, expected_ids):
                logger.warning(
                    f"Material IDs should be consecutive from 1 to {len(unique_ids)}"
                )
                logger.warning(f"Found IDs: {unique_ids}")

                # Create mapping for ID renumbering
                old_to_new = {
                    old.item(): new.item() for old, new in zip(unique_ids, expected_ids)
                }

                # Create a copy to avoid modifying original tensor
                field_data = field_data.clone()

                # Renumber non-zero IDs
                for old, new in old_to_new.items():
                    field_data[field_data == old] = new

                logger.info("Material IDs have been renumbered to be consecutive")

        # Determine if the field is 2D or 3D
        is_3d = len(resolution) == 3

        # Unpack resolution
        if len(resolution) == 3:
            nx, ny, nz = resolution
        else:
            nx, ny = resolution
            nz = 1

        # Calculate number of cells
        cell_count = nx * ny * nz

        # For STRUCTURED_POINTS, the dimensions in the header must be nx+1, ny+1, nz+1
        # because DIMENSIONS in the header refers to number of points, not cells
        vtk_dims = (nx + 1, ny + 1, nz + 1) if is_3d else (nx + 1, ny + 1, 1 + 1)

        # Ensure field_data has correct shape
        if field_data.numel() != cell_count:
            logger.critical("Field data size in the VTK file doesn't match cell count")
            raise ValueError(
                f"Field data size ({field_data.numel()}) doesn't match cell count ({cell_count})"
            )

        # Flatten the field data in Fortran order (column-major)
        field_data_flat = field_data.flatten(order="F")

        # Type mapping for Python struct
        type_map = {
            "char": "b",
            "short": "h",
            "int": "i",
            "long": "l",
            "unsigned_char": "B",
            "unsigned_short": "H",
            "unsigned_int": "I",
            "unsigned_long": "L",
            "float": "f",
            "double": "d",
        }

        if data_type not in type_map:
            logger.critical("Unsupported data type for VTK file")
            raise ValueError(f"Unsupported data type: {data_type}")

        struct_format = ">" + type_map[data_type]  # '>' for big-endian

        # Ensure data is on CPU for writing
        field_data_cpu = field_data_flat.cpu()

        # Write binary VTK file
        with open(filename, "wb") as f:
            # Write header (ASCII part) - ensuring exact format required by AMITEX_FFTP
            header = f"""# vtk DataFile Version 4.5
    {field_name}
    BINARY
    DATASET STRUCTURED_POINTS
    DIMENSIONS    {vtk_dims[0]}   {vtk_dims[1]}   {vtk_dims[2]}
    ORIGIN    {origin[0]:.3f}   {origin[1]:.3f}   {origin[2]:.3f}
    SPACING    {spacing[0]:.6f}    {spacing[1]:.6f}   {spacing[2]:.6f}
    CELL_DATA   {cell_count}
    SCALARS {field_name} {data_type}
    LOOKUP_TABLE default
    """
            f.write(header.encode("ascii"))

            # Write binary data in big-endian format
            for value in field_data_cpu:
                f.write(struct.pack(struct_format, int(value)))
