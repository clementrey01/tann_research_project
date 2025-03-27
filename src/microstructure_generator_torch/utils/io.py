"""
========================================================================================================================
INPUT/OUTPUT UTILITY FUNCTIONS
========================================================================================================================
Description:
------------
This module contains the functions to input and output files
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
import logging

from configuration.config import StructureParams
from utils.logging_utils import log_file, log_config


def create_unique_output_path(
    directory_path: str,
    filename: str,
) -> str:
    """
    Create a unique output path if it doesn't already exist.

    Parameters:
    -----------
    directory_path : str
        Absolute path of the directory

    filename : str
        Name of the filename

    Returns:
    --------
    output_path : str
        Unique output path
    """

    # Expand the user's home directory in the directory_path
    expanded_directory_path = os.path.expanduser(directory_path)

    # Create the base output path
    output_path = os.path.join(expanded_directory_path, filename)

    # Check if the output path exists
    if not os.path.exists(output_path):
        # Create the directory if it does not exist
        os.makedirs(output_path)
        return output_path
    else:
        # If the directory exists, find a unique name
        i = 1
        while True:
            unique_output_path = f"{output_path}_{i}"
            if not os.path.exists(unique_output_path):
                os.makedirs(unique_output_path)
                return unique_output_path
            i += 1


def save_metadata(
    metadata: dict,
    directory: str,
) -> str:
    """
    Save metadata dictionary to JSON file.

    Parameters:
    -----------
    metadata: dict
        Metadata dictionary

    directory: str
        Output directory

    Returns:
    --------
    None
    """

    metadata_filename = os.path.join(directory, "metadata.json")

    # Convert numpy arrays to lists for JSON serialization
    for key, value in metadata.items():
        if isinstance(value, np.ndarray):
            metadata[key] = value.tolist()

    # Save metadata to file
    with open(metadata_filename, "w") as f:
        json.dump(metadata, f, indent=4)

    return metadata_filename


def save_data(
    data: dict,
    directory: str,
) -> str:
    """
    Save metadata dictionary to JSON file.

    Parameters:
    -----------
    data: dict
        Data dictionary

    directory: str
        Output directory

    Returns:
    --------
    None
    """

    data_filename = os.path.join(directory, "data.json")

    # Convert numpy arrays to lists for JSON serialization
    for key, value in data.items():
        if isinstance(value, np.ndarray):
            data[key] = value.tolist()

    # Save metadata to file
    with open(data_filename, "w") as f:
        json.dump(data, f, indent=4)

    return data_filename


def load_metadata(
    logger: logging.Logger,
    filename: str,
) -> dict:
    """
    Load metadata dictionary from JSON file.

    Parameters:
    -----------
    logger: logging.Logger
        Logger initialized in main
    filename : str
        Input filename

    Returns:
    --------
    metadata : dict
        Metadata dictionary
    """

    with open(filename, "r") as f:
        metadata = json.load(f)
        if type(metadata) is not dict:
            logger.error("Metadata loding failed")
            raise TypeError("Metadata must be a dict.")

    log_file(logger, filename, "Loaded metadata from")
    return metadata


def load_params_from_file(
    logger: logging.Logger,
    filename: str,
    directory_path=".",
) -> object:
    """
    Load parameters from JSON file.

    Parameters:
    -----------
    logger: logging.Logger
        Logger initialized in main
    filename : str
        Input filename

    Returns:
    --------
    params : StructureParams
        Parameters object
    """

    full_path = os.path.join(directory_path, filename)

    params = StructureParams.load(full_path)

    # Validate loaded parameters
    valid, message = params.validate()  # type: ignore
    if not valid:
        logger.error(f"Parameter validation failed: {message}")
        raise ValueError(f"Invalid parameters in {full_path}: {message}")

    return params


def savefig(
    fig: plt.Figure,
    save_path: str,
    filename: str,
    dpi: int = 300,
) -> str | None:
    """
    Save a matplotlib figure with standardized settings.

    Parameters:
    -----------
    fig : plt.Figure
        The matplotlib figure to save

    save_path : str
        Full directory path

    filename : str
        Filename of file, with extension

    dpi : int, default=300
        Resolution for the saved figure

    Returns:
    --------
    str
        Full path to the saved figure or None if not saved
    """

    # Create directory if it doesn't exist
    if save_path and not os.path.exists(save_path):
        os.makedirs(save_path, exist_ok=True)

    # Create full path if filename is provided
    if filename and save_path:
        fullpath = os.path.join(save_path, filename)

        # Save the figure
        fig.savefig(fullpath, dpi=dpi, bbox_inches="tight")
        saved_path = fullpath
    else:
        saved_path = None

    return saved_path


def showfigs():
    return plt.show()


def log_params(
    logger: logging.Logger,
    params: StructureParams,
) -> None:
    """
    Return all parameters in logs

    Parameters:
    -----------
    logger: logging.Logger
        Logger itinialized in main
    params: StructureParams
        Parameter object

    Returns:
    --------
    None
    """

    log_config(logger, "Structure type", params.structure_type)
    dimension = "3d" if params.is_3d else "2d"
    log_config(logger, "Dimension", dimension)
    log_config(logger, "Domain size", params.domain_size)
    log_config(logger, "Resolution", params.resolution)
    log_config(logger, "Target porosity", f"{params.target_porosity:.3f}")
    log_config(logger, "Max attempts", params.max_attempts)
    log_config(logger, "Batch size", params.batch_size)
    log_config(logger, "Margin", params.margin)
    log_config(logger, "Type", params.size_distribution["type"])
    if params.size_distribution["type"] == "monodisperse":
        log_config(logger, "Radius", params.size_distribution["radius"])
    elif params.size_distribution["type"] == "lognormal":
        log_config(logger, "Mean radius", params.size_distribution["mean"])
        log_config(logger, "Standard deviation", params.size_distribution["sigma"])
        log_config(logger, "Min radius", params.size_distribution["min_radius"])
        log_config(logger, "Max radius", params.size_distribution["max_radius"])
    elif params.size_distribution["type"] == "normal":
        log_config(logger, "Mean radius", params.size_distribution["mean"])
        log_config(logger, "Standard deviation", params.size_distribution["sigma"])
        log_config(logger, "Min radius", params.size_distribution["min_radius"])
        log_config(logger, "Max radius", params.size_distribution["max_radius"])
    elif params.size_distribution["type"] == "uniform":
        log_config(logger, "Min radius", params.size_distribution["min_radius"])
        log_config(logger, "Max radius", params.size_distribution["max_radius"])
    elif params.size_distribution["type"] == "custom":
        log_config(logger, "Radii", params.size_distribution["radii"])
        log_config(logger, "Probabilities", params.size_distribution["probabilities"])
    log_config(logger, "Move factor", params.move_factor)
