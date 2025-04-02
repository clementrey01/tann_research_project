"""
========================================================================================================================
MAIN - MICROSTRUCTURE GENERATOR
========================================================================================================================
Description:
------------
This programs generates microstructures with specified geometry and topology.
"""

import argparse
import os
from datetime import datetime
import time

from configuration.config import StructureParams
from structures.sphere_packing import SpherePacking
from export.vtk_exporter import VTKexporter
from visualization.visualizer import Visualizer
from utils.io import (
    save_data,
    save_metadata,
    load_params_from_file,
    create_unique_output_path,
    savefig,
    showfigs,
    log_params,
)
from utils.logging_utils import (
    setup_logging,
    log_logo,
    log_header,
    log_subheader,
    log_spacer,
    log_progress,
    log_success,
    log_config,
    log_data,
    log_file,
    LogColors,
)


def parse_arguments():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description="Microstructure Generator")
    parser.add_argument("-c", "--config", type=str, help="Path to configuration file")
    parser.add_argument(
        "-n", "--number", type=int, help="Number of microstructures generated"
    )

    # Group for the visualization and save options
    io_group = parser.add_argument_group("Input/Output options")
    io_group.add_argument(
        "--save-vtk",
        action="store_true",
        default=False,
        help="Save VTK files (default: enabled)",
    )
    io_group.add_argument(
        "-v",
        "--visualize",
        action="store_true",
        default=False,
        help="Visualize microstructures (default: disabled)",
    )
    io_group.add_argument(
        "--save-images",
        action="store_true",
        default=False,
        help="Save microstructure images (default: disabled)",
    )
    io_group.add_argument(
        "--save-dist",
        action="store_true",
        default=False,
        help="Save distribution regression (default: disabled)",
    )
    io_group.add_argument(
        "--output-r-squared",
        action="store_true",
        default=True,
        help="Output r_squared to stdout for experiment tracking",
    )
    io_group.add_argument(
        "--save-logs",
        action="store_true",
        default=True,
        help="Save logs to file (default: disabled)",
    )
    io_group.add_argument(
        "--log-file",
        type=str,
        default="",
        help="Custom log filename (empty for auto-generated name)",
    )
    io_group.add_argument(
        "--all-outputs",
        action="store_true",
        default=False,
        help="Enable all outputs: save VTK, visualize, save images, and save logs",
    )

    # Output directory
    parser.add_argument(
        "-o",
        "--output-dir",
        type=str,
        default=".",
        help="Directory to save outputs (default: value from config file)",
    )

    # Option of log level
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help="Set the logging level",
    )

    args = parser.parse_args()

    # Si --all-outputs est spécifié, activer toutes les options de sortie
    if args.all_outputs:
        args.save_vtk = True
        args.visualize = True
        args.save_images = True
        args.save_logs = True

    return args


def main():
    """Main function to execute the microstructure generation pipeline"""
    # Parse command line arguments
    args = parse_arguments()

    # Setup output directory
    dir_path = args.output_dir
    expanded_dir_path = os.path.expanduser(dir_path)
    absolute_dir_path = os.path.abspath(expanded_dir_path)

    save_output = args.save_vtk or args.save_images

    # Setup logs file if requested
    if args.save_logs:
        log_dir_path = os.path.join(absolute_dir_path, "logs")
        os.makedirs(log_dir_path, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_file_path = f"{log_dir_path}/microstructure_gen_{timestamp}.log"
        # Set up logs
        logger = setup_logging(level=args.log_level, log_file=log_file_path)
    else:
        logger = setup_logging(level=args.log_level)

    # Start with a header
    log_logo(logger)

    # Load parameters
    log_header(logger, "Config parameters")
    if args.config:
        params = load_params_from_file(logger, args.config)
        log_config(logger, "File", args.config)
    else:
        # Use default parameters
        params = StructureParams()
        logger.info(f"{LogColors.BRIGHT_CYAN}Using default parameters{LogColors.RESET}")

    # Log number of structures
    num_structures = args.number if args.number else 1
    if args.number:
        log_config(logger, "Number of structures", num_structures)

    # Log parameters
    log_params(logger, params)

    # Generation setup
    dimension = "3d" if params.is_3d else "2d"
    log_spacer(logger, 1)
    if num_structures == 1:
        log_header(
            logger,
            f"Generating one {dimension} {params.structure_type} microstructure \
with domain size {params.domain_size}...",
        )
    else:
        log_header(
            logger,
            f"Generating {num_structures} {dimension} {params.structure_type} microstructures \
with domain size {params.domain_size}...",
        )

    if params.structure_type == "sphere_packing":
        # Initialize sphere packing
        structure = SpherePacking(domain_size=params.domain_size, is_3d=params.is_3d)

        # Initialize radii list
        all_radii = []

        # Structure generation loop
        for struct in range(num_structures):
            log_spacer(logger, 2)
            log_progress(logger, struct + 1, num_structures, "Generating structure")
            start_time = time.time()

            # Initialize variables to track the best results
            best_error = float("inf")
            best_radii = None
            best_centers = None
            best_porosity = None

            # Generate structure with detailed debug logging
            max_tries = 0
            structure.porosity = 0

            # Continue until the error is less than 10% or max_tries reaches 20

            while max_tries < 20:
                structure.generate(
                    size_distribution=params.size_distribution,
                    target_porosity=params.target_porosity,
                    max_attempts=params.max_attempts,
                    batch_size=params.batch_size,
                    move_factor=params.move_factor,
                    margin=params.margin,
                    logger=logger,
                )

                error = abs(
                    (structure.porosity - params.target_porosity)
                    / params.target_porosity
                )

                # Check if the current error is the smallest encountered
                if error < best_error:
                    best_error = error
                    best_radii = structure.radii  # Store the best radii
                    best_centers = structure.centers  # Store the best centers
                    best_porosity = structure.porosity

                if error < 0.1:
                    break

                max_tries += 1

            # Check if the maximum tries were reached
            if max_tries == 20:
                logger.error(
                    "Maximum tries reached without achieving the desired error."
                )

            structure.radii = best_radii
            structure.centers = best_centers
            structure.porosity = best_porosity

            # Log generation results
            log_spacer(logger, 1)
            log_success(
                logger,
                f"Generated {len(structure.centers)} spheres with porosity {structure.porosity:.3f}",
            )
            log_data(logger, f"Target porosity was {params.target_porosity:.3f}")
            end_time = time.time()
            log_data(logger, f"Elapsed time : {(end_time - start_time):.3f}")
            log_spacer(logger, 1)

            # Store radii
            all_radii.extend(structure.radii)

            # Create folder and filename
            if save_output:
                str_domain = (
                    "size"
                    + str(params.domain_size[0])
                    + "x"
                    + str(params.domain_size[1])
                )
                if params.is_3d:
                    str_domain += "x" + str(params.domain_size[2])

                if params.filename is None:
                    output_filename = f"{dimension}_{params.structure_type}_{params.size_distribution['type']}_{str_domain}_por{structure.porosity:.2f}"
                else:
                    output_filename = params.filename

                output_directory = create_unique_output_path(
                    args.output_dir, output_filename
                )
                log_spacer(logger, 1)
                log_file(logger, output_directory, "Created output directory")

            if args.save_vtk:
                # Create voxel grid
                grid = structure.create_voxel_grid(params.resolution)
                log_data(logger, f"Created voxel grid with {len(grid)} points")

                # Assign material and zone data
                material_data, zone_data = structure.assign_material_and_zone(
                    grid, params.resolution, logger
                )

                # Log data shape information
                logger.info("Assigned material and zone data")
                log_data(
                    logger,
                    f"Material data shape: {material_data.shape}, unique values: {list(set(material_data.flatten()))}",
                )
                log_data(
                    logger,
                    f"Zone data shape: {zone_data.shape}, unique values: {list(set(zone_data.flatten()))}",
                )

                # Export to VTK
                vtk_files = VTKexporter.export_vtk_structured(
                    logger,
                    output_filename,
                    output_directory,
                    material_data,
                    zone_data,
                    params.resolution,
                )

                # Log exported files
                log_spacer(logger, 1)
                for vtk_file in vtk_files:
                    log_file(logger, vtk_file, "Exported AMITEX-compatible VTK file")

            if save_output:
                # Build metadata
                formatted_porosity = f"{structure.porosity:.3f}"
                metadata = {
                    "structure_type": params.structure_type,
                    "is_3d": params.is_3d,
                    "size_distribution": params.size_distribution,
                    "domain_size": params.domain_size,
                    "resolution": params.resolution,
                    "target_porosity": params.target_porosity,
                    "porosity": formatted_porosity,
                    "num_spheres": len(structure.centers)
                    if structure.centers is not None
                    else 0,
                    "max_attempts": params.max_attempts,
                    "batch_size": params.batch_size,
                    "margin": params.margin,
                    "move_factor": params.move_factor,
                }

                # Save metadata
                log_spacer(logger, 1)
                metadata_file = save_metadata(metadata, output_directory)
                log_file(logger, metadata_file, "Saved metadata")

                # Save data
                data = {"radii": structure.radii, "centers": structure.centers}
                data_file = save_data(data, output_directory)
                log_file(logger, data_file, "Saved data")

            # Generating figures if requested
            if args.visualize or args.save_images:
                log_subheader(logger, "Generating figures...")

                viz_data = structure.visualize()

                # Plot sphere packing
                fig_packing = Visualizer().plot_sphere_packing(
                    viz_data,
                )

                # Plot size distribution
                dist_plot = Visualizer().plot_size_distribution(
                    structure.radii,
                    bins=30,
                )

                if args.save_images:
                    packing_path = savefig(
                        fig_packing, output_directory, "sphere_packing.png"
                    )
                    dist_path = savefig(
                        dist_plot, output_directory, "size_distribution.png"
                    )

                    log_file(logger, packing_path, "Saved sphere packing visualization")
                    log_file(logger, dist_path, "Saved size distribution visualization")

                if args.visualize:
                    showfigs()

            log_spacer(logger, 1)
            log_success(
                logger, f"Generated microstructure {struct + 1}/{num_structures}"
            )

        # Check overall distribution for multiple structures
        if args.visualize or args.save_images or args.save_dist:
            if num_structures > 1:
                log_spacer(logger, 1)
                logger.info(
                    f"{LogColors.BRIGHT_BLUE}Checking overall size distribution...{LogColors.RESET}"
                )
                fit_dir_path = os.path.join(expanded_dir_path, "fit")
                os.makedirs(fit_dir_path, exist_ok=True)
                metadata_dist, all_dist_plot = Visualizer().checkdistribution(
                    logger,
                    all_radii,
                    params.size_distribution,
                    params.target_porosity,
                    num_structures,
                    dimension,
                )

                if args.output_r_squared:
                    # Print the r_squared value to stdout
                    print(f"r_squared: {metadata_dist['r_squared']}")

                # Save files
                if args.save_dist or args.save_images:
                    filename = f"{dimension}_{params.size_distribution['type']}_{params.target_porosity}"
                    output_dir = create_unique_output_path(fit_dir_path, filename)
                    metadata_path = save_metadata(metadata_dist, output_dir)
                    img_path = savefig(all_dist_plot, output_dir, "distribution.png")

                    # Log the results
                    log_file(logger, metadata_path, "Saved metadata to")
                    log_file(logger, img_path, "Saved distribution plot to")

                # Visualize
                if args.visualize:
                    showfigs()

    else:
        logger.error(
            f"{LogColors.BRIGHT_RED}Unsupported structure type: {params.structure_type}{LogColors.RESET}"
        )
        return

    # Final completion message
    if num_structures > 1:
        log_header(logger, "All Microstructures Successfully Generated")
    else:
        log_header(logger, "Microstructure Successfully Generated")

    # Log a summary
    logger.info(f"{LogColors.BRIGHT_GREEN}Summary:{LogColors.RESET}")
    logger.info(
        f"{LogColors.BRIGHT_GREEN}- Generated: {num_structures} {dimension} {params.structure_type} structure(s){LogColors.RESET}"
    )
    logger.info(
        f"{LogColors.BRIGHT_GREEN}- Final porosity: {structure.porosity:.3f} (target: {params.target_porosity:.3f}){LogColors.RESET}"
    )
    if save_output:
        logger.info(
            f"{LogColors.BRIGHT_GREEN}- Output directory: {output_directory}{LogColors.RESET}"
        )

    # Send warnings if some outputs are missing
    log_spacer(logger, 1)
    if save_output and args.output_dir == ".":
        logger.warning(
            "No directory was specified so data was saved in current directory.\
Use -o or --output-dir to specify a directory."
        )
    if not args.save_vtk:
        logger.warning(
            "Microstructures were not saved. If you want to save them, use --save-vtk"
        )
    if not args.save_images:
        logger.warning("No figure saved. If you want to save them, use --save-images")
    if not args.visualize:
        logger.warning(
            "No figure displayed. If you want to display them, use --visualize"
        )
    if not args.save_logs:
        logger.warning("No logs saved. If you want to save them, use --save-logs")
    if not save_output or not args.visualize or not args.save_logs:
        logger.info(
            f"{LogColors.BRIGHT_CYAN}--all-outputs can be used to save and display everything"
        )

    # Display log path
    if args.save_logs:
        logger.info(
            f"{LogColors.BRIGHT_YELLOW}Log saved to: {log_file_path}{LogColors.RESET}"
        )


if __name__ == "__main__":
    main()
