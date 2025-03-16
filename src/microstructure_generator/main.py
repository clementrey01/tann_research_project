#!/usr/bin/env python3

"""
========================================================================================================================
MAIN - MICROSTRUCTURE GENERATOR
========================================================================================================================
Description:
------------
This programs generates microstructures with specified geometry and topology.
"""


# ----------------------------------------------------------------------------------------------------------------------
# 1. IMPORT LIBRARIES
# ----------------------------------------------------------------------------------------------------------------------

import argparse
import logging
from configuration.config import StructureParams
from structures.sphere_packing import SpherePacking
from export.vtk_exporter import VTKexporter
from visualization.visualizer import Visualizer
from utils.io import save_metadata, load_params_from_file, create_unique_output_path



# ----------------------------------------------------------------------------------------------------------------------
# 2. SETUP LOGGING IN TERMINAL
# ----------------------------------------------------------------------------------------------------------------------

def setup_logging(log_level='INFO'):
    """Set up logging configuration"""

    numeric_level = getattr(logging, log_level.upper(), None)
    if not isinstance(numeric_level, int):
        raise ValueError(f'Invalid log level: {log_level}')
    
    logging.basicConfig(
        level=numeric_level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%H:%M:%S'
    )



# ----------------------------------------------------------------------------------------------------------------------
# 3. PAR ARGUMENTS INPUTTED FROM THE TERMINAL
# ----------------------------------------------------------------------------------------------------------------------

def parse_arguments():
    """Parse command line arguments"""

    parser = argparse.ArgumentParser(description='Microstructure Generator')
    parser.add_argument('-c', '--config', type=str, help='Path to configuration file')
    parser.add_argument('-v', '--visualize', action='store_true', help='Visualize the microstructure')
    parser.add_argument('--log-level', type=str, default='INFO', 
                        choices=['DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL'],
                        help='Set the logging level')
    return parser.parse_args()



# ----------------------------------------------------------------------------------------------------------------------
# 4. MAIN FUNCTION
# ----------------------------------------------------------------------------------------------------------------------

def main():
    """Main function to execute the microstructure generation pipeline"""


    ## ---------------------------------------- LOAD PARAMETERS --------------------------------------------------------

    # Parse command line arguments
    args = parse_arguments()
    setup_logging(args.log_level)
    
    # Load arg parameters - json parameters file and visualization
    if args.config:
        params = load_params_from_file(args.config)
        logging.info(f"Loaded parameters from {args.config}")
    else:
        # Use default parameters
        params = StructureParams()
        logging.info("Using default parameters")

    ## ------------------------------------- GENERATE MICROSTRUCTURE ---------------------------------------------------

    # Generate microstructure
    if params.is_3d :
        dimension = '3d'
    else:
        dimension = '2d'

    logging.info(f"Generating {dimension} {params.structure_type} microstructure...")
    
    if params.structure_type == 'sphere_packing':

        # Initialize sphere packing
        structure = SpherePacking(domain_size=params.domain_size, is_3d=params.is_3d)
        
        # Generate sphere packing
        if params.packing_mode == 'monodisperse':
            structure.generate(
                mode='monodisperse',
                radius=params.sphere_radius,
                target_porosity=params.target_porosity,
                max_attempts=params.max_attempts
            )
        elif params.packing_mode == 'polydisperse':
            structure.generate(
                mode='polydisperse',
                size_distribution=params.size_distribution,
                target_porosity=params.target_porosity,
                max_attempts=params.max_attempts
            )
        else:
            raise ValueError(f"Unknown packing mode: {params.packing_mode}")
        
        # Create voxel grid
        grid = structure.create_voxel_grid(params.resolution)
        logging.info(f"Created voxel grid with {len(grid)} points")
        
        # Assign material and zone data
        material_data, zone_data = structure.assign_material_and_zone(grid)
        logging.info("Assigned material and zone data")

        ## ------------------------------------- EXPORT STRUCTURE ------------------------------------------------------

        # Create folder and filename 
        if params.filename is None:
            output_filename = f"{params.structure_type}_{params.packing_mode}_{params.domain_size}_{structure.porosity:.2f}"
        else:
            output_filename = params.filename
        output_directory = create_unique_output_path(params.directory_path, output_filename)

        # Export to VTK
        VTKexporter.export_vtk_structured(
            output_filename,
            output_directory, 
            grid, 
            material_data, 
            zone_data, 
            params.resolution
        )

        formatted_porosity = f"{structure.porosity:.3f}"
        # Save metadata
        metadata = {
            'structure_type': params.structure_type,
            'packing_mode': params.packing_mode,
            'size distribution' : params.size_distribution,
            'domain_size': params.domain_size,
            'resolution': params.resolution,
            'is_3d': params.is_3d,
            'porosity': formatted_porosity,
            'num_spheres': len(structure.centers) if structure.centers is not None else 0
        }
        
        save_metadata(metadata, output_filename, output_directory)
        
        # Visualize if requested
        if args.visualize:
            logging.info("Visualizing microstructure...")
            viz_data = structure.visualize()
            Visualizer().plot_sphere_packing(viz_data, show=params.show_plot,
                                                          directory=output_directory, filename=output_filename)
            Visualizer().plot_size_distribution(structure.radii, bins=30, show=True, 
                                                directory=output_directory, filename=output_filename)
    
    else:
        logging.error(f"Unsupported structure type: {params.structure_type}")
        return
    
    logging.info("Microstructure generation complete")

if __name__ == "__main__":
    main()