
"""
========================================================================================================================
PARAMETERS
========================================================================================================================
Description:
------------
This module contains the functions to read and export the parameters
"""



# ----------------------------------------------------------------------------------------------------------------------
# 1. IMPORT LIBRARIES
# ----------------------------------------------------------------------------------------------------------------------
import json



# ----------------------------------------------------------------------------------------------------------------------
# 2. PARAMTERS CLASS
# ----------------------------------------------------------------------------------------------------------------------

class StructureParams:
    """
    Class to store and manage parameters for microstructure generation.
    """
    
    def __init__(self):
        """Initialize with default parameters"""
        # General parameters
        self.structure_type = 'sphere_packing'  # 'sphere_packing', etc.
        self.is_3d = True
        self.domain_size = [1.0, 1.0, 1.0]  # [x, y, z] or [x, y] for 2D
        self.resolution = [100, 100, 100]    # Grid resolution
        
        # Sphere packing parameters
        if self.structure_type == 'sphere_packing':
            self.packing_mode = 'monodisperse'   # 'monodisperse' or 'polydisperse'
            self.sphere_radius = 0.1             # For monodisperse packing
            self.target_porosity = 0.4           # Target porosity
            self.max_attempts = 10000            # Maximum placement attempts
        
            # Size distribution for polydisperse packing
            self.size_distribution = {
                'type': 'uniform',             # 'lognormal', 'uniform', or 'custom'
                'min_radius': 0.05,              # Minimum radius
                'max_radius': 0.25,               # Maximum radius
            }
        
        # Visualization parameters
        self.show_plot = False               # Show plot interactively

        # Storing the data
        self.directory_path = '.'            # Directory path to save the data
        self.filename = None     # Filename to save the data
    


    # ----------------------------------------------------------------------------------------------------------------------
    # 2.1 CONVERT PARAMETERS TO DICTIONARY
    # ----------------------------------------------------------------------------------------------------------------------

    def to_dict(self):
        """Convert parameters to dictionary"""
        return {
            'structure_type': self.structure_type,
            'is_3d': self.is_3d,
            'domain_size': self.domain_size,
            'resolution': self.resolution,
            'packing_mode': self.packing_mode,
            'sphere_radius': self.sphere_radius,
            'target_porosity': self.target_porosity,
            'max_attempts': self.max_attempts,
            'size_distribution': self.size_distribution,
            'show_plot': self.show_plot,
            'directory_path': self.directory_path,
            'filename': self.filename
        }



    # ----------------------------------------------------------------------------------------------------------------------
    # 2.2 LOAD PARAMETERS FROM DICTIONARY
    # ----------------------------------------------------------------------------------------------------------------------

    def from_dict(self, params_dict):
        """Load parameters from dictionary"""
        for key, value in params_dict.items():
            if hasattr(self, key):
                setattr(self, key, value)
        return self



    # ----------------------------------------------------------------------------------------------------------------------
    # 2.3 SAVE PARAMETERS TO JSON FILE
    # ----------------------------------------------------------------------------------------------------------------------

    def save(self, filename):
        """Save parameters to JSON file"""
        with open(filename, 'w') as f:
            json.dump(self.to_dict(), f, indent=4)



    # ----------------------------------------------------------------------------------------------------------------------
    # 2.4 LOAD PARAMETERS FROM JSON FILE
    # ----------------------------------------------------------------------------------------------------------------------

    @classmethod
    def load(cls, filename):
        """Load parameters from JSON file"""
        with open(filename, 'r') as f:
            params_dict = json.load(f)
        
        params = cls()
        return params.from_dict(params_dict)



    # ----------------------------------------------------------------------------------------------------------------------
    # 2.5 VALIDATE PARAMETERS
    # ----------------------------------------------------------------------------------------------------------------------

    def validate(self):
        """Validate parameters"""
        # Check domain size
        if self.is_3d and len(self.domain_size) != 3:
            return False, "3D domain requires 3 dimensions"
        elif not self.is_3d and len(self.domain_size) < 2:
            return False, "2D domain requires at least 2 dimensions"
        
        # Check resolution
        if self.is_3d and len(self.resolution) != 3:
            return False, "3D domain requires 3D resolution"
        elif not self.is_3d and len(self.resolution) < 2:
            return False, "2D domain requires at least 2D resolution"
        
        # Check porosity
        if not 0 < self.target_porosity < 1:
            return False, "Porosity must be between 0 and 1"
        
        # Specific checks for sphere packing
        if self.structure_type == 'sphere_packing':
            if self.packing_mode == 'monodisperse':
                if self.sphere_radius <= 0:
                    return False, "Sphere radius must be positive"
                
                # Check if radius is too large for domain
                max_dimension = min(self.domain_size)
                if self.sphere_radius > max_dimension / 2:
                    return False, f"Sphere radius ({self.sphere_radius}) is too large for domain (max allowed: {max_dimension/2})"
            
            elif self.packing_mode == 'polydisperse':
                if self.size_distribution['type'] == 'lognormal':
                    if self.size_distribution['mean'] <= 0:
                        return False, "Mean radius must be positive"
                    if self.size_distribution['sigma'] <= 0:
                        return False, "Sigma must be positive"
                
                elif self.size_distribution['type'] == 'uniform':
                    if self.size_distribution['min_radius'] <= 0:
                        return False, "Minimum radius must be positive"
                    if self.size_distribution['max_radius'] <= self.size_distribution['min_radius']:
                        return False, "Maximum radius must be greater than minimum radius"


                elif self.size_distribution['type'] == 'normal':
                    if self.size_distribution['mean'] <= 0:
                        return False, "Mean radius must be positive"
                    if self.size_distribution['sigma'] <= 0:
                        return False, "Sigma must be positive"
                
                elif self.size_distribution['type'] == 'custom':
                    if 'radii' not in self.size_distribution or not self.size_distribution['radii']:
                        return False, "Custom distribution must specify radii"
                    if any(r <= 0 for r in self.size_distribution['radii']):
                        return False, "All radii must be positive"
        
                else:
                    return False, f"Unknown size distribution type: {self.size_distribution['type']}"
        
        else:
            return False, f"Unsupported structure type: {self.structure_type}"
        
        return True, "Parameters are valid"



# ----------------------------------------------------------------------------------------------------------------------
# 3. EXAMPLE USAGE
# ----------------------------------------------------------------------------------------------------------------------

if __name__ == "__main__":
    # Create default parameters
    params = StructureParams()
    
    # Modify some parameters
    params.domain_size = [2.0, 2.0, 2.0]
    params.resolution = [200, 200, 200]
    params.packing_mode = 'polydisperse'
    params.size_distribution = {
        'type': 'lognormal',
        'mean': 0.15,
        'sigma': 0.4,
        'min_radius': 0.05,
        'max_radius': 0.5
    }
    
    # Validate parameters
    valid, message = params.validate()
    if valid:
        print("Parameters are valid")
        # Save parameters to file
        params.save("example_params.json")
        print("Parameters saved to example_params.json")
    else:
        print(f"Parameter validation failed: {message}")