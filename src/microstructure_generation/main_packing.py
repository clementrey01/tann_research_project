from sphere_packing import *
import matplotlib.pyplot as plt

# Parameters
params = {
    '3d_monodisperse': {
        'domain_size': (1.0, 1.0, 1.0),  # Size of the 3D domain
        'radius': 0.05,  # Radius of the spheres
        'target_porosity': 0.1,  # Target porosity of the packing
        'resolution': [100, 100, 100],  # Resolution of the packing
        'filename': 'monodisperse_3d'  # Output filename
    },

    '3d_polydisperse': {
        'domain_size': (1.0, 1.0, 1.0),  # Size of the 3D domain
        'size_dist': {  # Size distribution parameters
            'type': 'lognormal',  # Distribution type
            'mean': 0.05,  # Mean radius
            'sigma': 0.1,  # Standard deviation
            'min_radius': 0.01,  # Minimum radius
            'max_radius': 0.12  # Maximum radius
        },
        'target_porosity': 0.2,  # Target porosity of the packing
        'resolution': [100, 100, 100],  # Resolution of the packing
        'filename': 'polydisperse_3d'  # Output filename
    },

    '2d_monodisperse': {
        'domain_size': (1.0, 2.0, 0.0),  # Size of the 2D domain
        'radius': 0.02,  # Radius of the spheres
        'target_porosity': 0.2,  # Target porosity of the packing
        'resolution': [100, 100],  # Resolution of the packing
        'filename': 'monodisperse_2d'  # Output filename
    },

    '2d_polydisperse': {
        'domain_size': (1.0, 1.0, 0.0),  # Size of the 2D domain
        'size_dist': {  # Size distribution parameters
            'type': 'custom',  # Distribution type
            'radii': [0.07, 0.05, 0.03],  # List of radii
            'probabilities': [0.3, 0.5, 0.2]  # Corresponding probabilities
        },
        'target_porosity': 0.2,  # Target porosity of the packing
        'resolution': [100, 100],  # Resolution of the packing
        'filename': 'polydisperse_2d'  # Output filename
    }
}


# Functions
def create_3d_monodisperse_example(params):
    print("\n=== 3D Monodisperse Example ===")
    packer_3d = SpherePacking(domain_size=params['domain_size'], is_3d=True)
    packer_3d.generate_monodisperse(radius=params['radius'], target_porosity=params['target_porosity'])
    packer_3d.visualize()
    packer_3d.calculate_radius_distribution()
    packer_3d.generate_material_and_zone_vtk(params['resolution'], params['filename'])

def create_3d_polydisperse_example(params):
    print("\n=== 3D Polydisperse Example ===")
    packer_3d_poly = SpherePacking(domain_size=params['domain_size'], is_3d=True)
    packer_3d_poly.generate_polydisperse(params['size_dist'], target_porosity=params['target_porosity'])
    packer_3d_poly.visualize()
    packer_3d_poly.calculate_radius_distribution()
    packer_3d_poly.generate_material_and_zone_vtk(params['resolution'], params['filename'])

def create_2d_monodisperse_example(params):
    print("\n=== 2D Monodisperse Example ===")
    packer_2d = SpherePacking(domain_size=params['domain_size'], is_3d=False)
    packer_2d.generate_monodisperse(radius=params['radius'], target_porosity=params['target_porosity'])
    packer_2d.visualize()
    packer_2d.calculate_radius_distribution()
    packer_2d.generate_material_and_zone_vtk(params['resolution'], params['filename'])


def create_2d_polydisperse_example(params):
    print("\n=== 2D Polydisperse Example ===")
    packer_2d_poly = SpherePacking(domain_size=params['domain_size'], is_3d=False)
    packer_2d_poly.generate_polydisperse(params['size_dist'], target_porosity=params['target_porosity'])
    packer_2d_poly.visualize()
    packer_2d_poly.calculate_radius_distribution()
    packer_2d_poly.generate_material_and_zone_vtk(params['resolution'], params['filename'])

# Main
create_3d_monodisperse_example(params['3d_monodisperse'])
create_3d_polydisperse_example(params['3d_polydisperse'])
create_2d_monodisperse_example(params['2d_monodisperse'])
create_2d_polydisperse_example(params['2d_polydisperse'])
plt.show()