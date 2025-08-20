import numpy as np

def stack_raw_files(
    width,
    height,
    depth,
    buffer_slices,
    num_files,
    root_name,
    root_dir,
    output_name,
):
    dtype = np.uint8

    # Liste pour empiler
    stacks = []

    for i in range(1, num_files + 1):
        filename = f"{root_dir}{root_name}_{i}.raw"
        print(f"Processing: {filename}")

        with open(filename, "rb") as f:
            volume = np.frombuffer(f.read(), dtype=dtype)

        # Reformate en (slices, height, width)
        volume = volume.reshape((depth, height, width))

        if i < num_files:
            # Retirer les buffer slices à la fin
            keep_slices = depth - buffer_slices
            if keep_slices <= 0:
                raise ValueError(f"Buffer slices too large for {filename}")
            volume = volume[:keep_slices]
        else:
            # Dernier fichier → garder tout
            pass

        stacks.append(volume)

    # Empile sur l'axe des slices
    full_stack = np.concatenate(stacks, axis=0)

    print(f"Final stack shape: {full_stack.shape}")

    # Sauvegarde
    output_path = f"{root_dir}{output_name}"
    with open(output_path, "wb") as f:
        f.write(full_stack.astype(np.uint8).tobytes())

    print(f"Stack saved to: {output_path}")

# Exemple d'appel
stack_raw_files(
    width=320,
    height=267,
    depth=300,
    buffer_slices=20,
    num_files=5,
    root_name="Substack_trial",
    root_dir="/home/clement/Documents/Professionnel/ENS/M2/Stage/Synchrotron/3D analysis images/",
    output_name="Substack_trial_stack.raw",
)
