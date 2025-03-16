import numpy as np

def write_to_vtk(step, data_name, data, nx, ny, dx, dy, nz=None, dz=None):
    """
    Write 2D or 3D data to a VTK file for visualization in ParaView.

    Parameters:
        step (str): Identifier for the file (e.g., time step).
        data_name (str): Name of the scalar field (e.g., "temperature").
        data (numpy array): Scalar data to save (2D or 3D).
        nx, ny (int): Number of grid points in x and y directions.
        dx, dy (float): Grid spacing in x and y directions.
        nz (int, optional): Number of grid points in z direction for 3D data.
        dz (float, optional): Grid spacing in z direction for 3D data.
    """
    # For 2D data
    if nz is None:
        filename = f'time_{step}.vtk'
        with open(filename, 'w') as file:
            nz = 1
            npoin = nx * ny * nz  # Total number of points
            
            # Write VTK file header
            file.write('# vtk DataFile Version 3.0\n')
            file.write('vtk output\n')
            file.write('ASCII\n')
            
            # Geometry specification
            file.write('DATASET STRUCTURED_GRID\n')
            file.write(f'DIMENSIONS {nx} {ny} {nz}\n')
            file.write(f'POINTS {npoin} float\n')
            
            # Grid points
            z = 0.0  # Fixed for 2D
            for i in range(nx):
                for j in range(ny):
                    x = i * dx
                    y = j * dy
                    file.write(f'{x} {y} {z}\n')
            
            # Write scalar data
            file.write(f'POINT_DATA {npoin}\n')
            file.write(f'SCALARS {data_name} float 1\n')
            file.write('LOOKUP_TABLE default\n')
            
            for i in range(nx):
                for j in range(ny):
                    file.write(f'{data[i, j]}\n')
    
    # For 3D data
    else:
        filename = f'time_{step}.vtk'
        with open(filename, 'w') as file:
            npoin = nx * ny * nz  # Total number of points
            
            # Write VTK file header
            file.write('# vtk DataFile Version 3.0\n')
            file.write('vtk output\n')
            file.write('ASCII\n')
            
            # Geometry specification
            file.write('DATASET STRUCTURED_GRID\n')
            file.write(f'DIMENSIONS {nx} {ny} {nz}\n')
            file.write(f'POINTS {npoin} float\n')
            
            # Grid points
            for i in range(nx):
                for j in range(ny):
                    for k in range(nz):
                        x = i * dx
                        y = j * dy
                        z = k * dz
                        file.write(f'{x} {y} {z}\n')
            
            # Write scalar data
            file.write(f'POINT_DATA {npoin}\n')
            file.write(f'SCALARS {data_name} float 1\n')
            file.write('LOOKUP_TABLE default\n')
            
            for i in range(nx):
                for j in range(ny):
                    for k in range(nz):
                        file.write(f'{data[i, j, k]}\n')

# Generate random 2D data
nx, ny = 100, 100
dx, dy = 1, 1
data_2d = np.random.rand(nx, ny)

write_to_vtk(step='0_2D', data_name="Random", data=data_2d, nx=nx, ny=ny, dx=dx, dy=dy)

# Generate random 3D data
nz = 100
dz = 1
data_3d = np.random.rand(nx, ny, nz)

write_to_vtk(step='0_3D', data_name="Random", data=data_3d, nx=nx, ny=ny, dx=dx, dy=dy, nz=nz, dz=dz)
