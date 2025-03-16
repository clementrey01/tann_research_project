"""
========================================================================================================================
INPUT/OUTPUT UTILITY FUNCTIONS
========================================================================================================================
Description:
------------
This module contains the functions to input and output files
"""



# ----------------------------------------------------------------------------------------------------------------------
# 1. IMPORT LIBRARIES
# ----------------------------------------------------------------------------------------------------------------------

import os
import json
import numpy as np
import logging
from config import StructureParams



# ----------------------------------------------------------------------------------------------------------------------
# 2. SAVE METADATA
# ----------------------------------------------------------------------------------------------------------------------

def save_metadata(metadata, filename, directory_path='.'):
    """
    Save metadata dictionary to JSON file.
    
    Parameters:
    -----------
    metadata: dict
        Metadata dictionary
    filename: str
        Output filename
    directory_path: str
        Directory where the json is saved. By default, working directory
    
    Returns:
    --------
    None
    """

    full_path = os.path.join(directory_path, filename)
    metadata_filename = full_path + '_metadata.json'

    # Convert numpy arrays to lists for JSON serialization
    for key, value in metadata.items():
        if isinstance(value, np.ndarray):
            metadata[key] = value.tolist()
    
    # Create output directory if it doesn't exist
    output_dir = os.path.dirname(full_path)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # Save metadata to file
    with open(metadata_filename, 'w') as f:
        json.dump(metadata, f, indent=4)
    
    logging.info(f"Saved metadata to {metadata_filename}")



# ----------------------------------------------------------------------------------------------------------------------
# 3. LOAD METADATA
# ----------------------------------------------------------------------------------------------------------------------

def load_metadata(filename):
    """
    Load metadata dictionary from JSON file.
    
    Parameters:
    -----------
    filename : str
        Input filename
    directory_path : str
        Directory where the json is loaded. By default, working directory
    
    Returns:
    --------
    metadata : dict
        Metadata dictionary
    """
    with open(filename, 'r') as f:
        metadata = json.load(f)
    
    logging.info(f"Loaded metadata from {filename}")
    return metadata



# ----------------------------------------------------------------------------------------------------------------------
# 4. LOAD PARAMETERS FROM FILE
# ----------------------------------------------------------------------------------------------------------------------

def load_params_from_file(filename, directory_path='.'):
    """
    Load parameters from JSON file.
    
    Parameters:
    -----------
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
    valid, message = params.validate()
    if not valid:
        logging.error(f"Parameter validation failed: {message}")
        raise ValueError(f"Invalid parameters in {full_path}: {message}")
    
    return params