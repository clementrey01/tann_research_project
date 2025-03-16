#!/usr/bin/env python3
import os
import argparse
import logging
import numpy as np
from config import StructureParams
from structures.sphere_packing import SpherePacking
from export.vtk_exporter import VTKexporter
from visualization.visualizer import Visualizer
from utils.io import save_metadata, load_params_from_file

def setup_logging(log_level='INFO'):
    """Set up logging configuration"""
    numeric_level = getattr(logging, log_level.upper(), None)
    if not isinstance(numeric_level, int):
        raise ValueError(f'Invalid log level: {log_level}')
    
    logging.basicConfig(
        level=numeric_level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

def parse_arguments():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description='Microstructure Generator')
    parser.add_argument('-c', '--config', type=str, help='Path to configuration file')
    parser.add_argument('-v', '--visualize', action='store_true', help='Visualize the microstructure')
    parser.add_argument('--log-level', type=str, default='INFO', 
                        choices=['DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL'],
                        help='Set the logging level')
    return parser.parse_args()

def main():
    """Main function to execute the microstructure generation pipeline"""
    # Parse command line arguments
    args = parse_arguments()
    setup_logging(args.log_level)
    
    # Load parameters
    if args.config:
        params = load_params_from_file(args.config)
        logging.info(f"Loaded parameters from {args.config}")
    else:
        # Use default parameters
        params = StructureParams()
        logging.info("Using default parameters")

    # Create output directory if it doesn't exist
    if not os.path.exists(params.directory_path):
        os.makedirs(params.directory_path)
    
    # Generate microstructure
    logging.info(f"Generating {params.structure_type} microstructure...")
    
    if params.structure_type == 'sphere_packing':
        # Initialize sphere packing
        structure = SpherePacking(domain_size=params.domain_size, is_3d=params.is_3d)
        generate_success = False
        
        # Generate sphere packing
        if params.packing_mode == 'monodisperse':
            generate_success = structure.generate(
                mode='monodisperse',
                radius=params.sphere_radius,
                target_porosity=params.target_porosity,
                max_attempts=params.max_attempts
            )
        elif params.packing_mode == 'polydisperse':
            generate_success = structure.generate(
                mode='polydisperse',
                size_distribution=params.size_distribution,
                target_porosity=params.target_porosity,
                max_attempts=params.max_attempts
            )
        else:
            raise ValueError(f"Unknown packing mode: {params.packing_mode}")
        
        if generate_success and structure.centers is not None:
            logging.info(f"Generated {len(structure.centers)} spheres with porosity {structure.porosity:.4f}")
        
        # Create voxel grid
        grid = structure.create_voxel_grid(params.resolution)
        logging.info(f"Created voxel grid with {len(grid)} points")
        
        # Assign material and zone data
        material_data, zone_data = structure.assign_material_and_zone(grid)
        logging.info("Assigned material and zone data")

        # Export to VTK
        VTKexporter.export_vtk_structured(
            params.filename,
            params.directory_path, 
            grid, 
            material_data, 
            zone_data, 
            params.resolution
        )
        
        # Save metadata
        metadata = {
            'structure_type': params.structure_type,
            'packing_mode': params.packing_mode,
            'domain_size': params.domain_size,
            'resolution': params.resolution,
            'is_3d': params.is_3d,
            'porosity': structure.porosity,
            'num_spheres': len(structure.centers) if structure.centers is not None else 0
        }
        
        save_metadata(metadata, params.filename, params.directory_path)
        
        # Visualize if requested
        if args.visualize:
            logging.info("Visualizing microstructure...")
            viz_data = structure.visualize()
            visualizer = Visualizer()
            fig = visualizer.plot_sphere_packing(viz_data)
            
            # Save visualization
            viz_file = os.path.join(params.directory_path, f"{params.filename}_viz.png")
            fig.savefig(viz_file, dpi=300, bbox_inches='tight')
            logging.info(f"Saved visualization to {viz_file}")
            
            # Show visualization (will block until closed)
            if params.show_plot:
                import matplotlib.pyplot as plt
                plt.show()
    
    else:
        logging.error(f"Unsupported structure type: {params.structure_type}")
        return
    
    logging.info("Microstructure generation complete")

if __name__ == "__main__":
    main()