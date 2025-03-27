import json
import os
import sys
import subprocess

# Paths to files
MAIN = "~/tann-research-project/src/microstructure_generator/main.py"
CONFIG_DIR = "~/tann-research-project/src/simulations/simu_params/"
RESULTS_FILE = "~/tann-research-project/data/results/results.json"
OUTPUT_DIR = "~/tann-research-project/data/generated_microstructures/"


# Parameters
NUMBER_OF_GENERATIONS = 2000
DIST_TYPES = ["lognormal", "normal", "uniform"]
MEANS = [0.02, 0.05, 0.1]
STDS = [0.005, 0.02, 0.05]
POROSITIES = [0.1, 0.2, 0.3]
MIN_RADIUS_THRESHOLD = 0.001
MAX_RADIUS_THRESHOLD = 0.15
MIN_RADII_UNIFORM = [0.005, 0.02, 0.05]
MAX_RADII_UNIFORM = [0.06, 0.1, 0.15]
DIMENSIONS = [False]

# NUMBER_OF_GENERATIONS = 2000
# DIST_TYPES = ["normal"]
# MEANS = [0.05]
# STDS = [0.005]
# POROSITIES = [0.2]
# MIN_RADIUS_THRESHOLD = 0.001
# MAX_RADIUS_THRESHOLD = 0.15
# MIN_RADII_UNIFORM = [0.05]
# MAX_RADII_UNIFORM = [0.1]
# DIMENSIONS = [False]


# Develop paths to absolute path
main_script_exp = os.path.abspath(os.path.expanduser(MAIN))
config_dir_exp = os.path.abspath(os.path.expanduser(CONFIG_DIR))
results_file_exp = os.path.abspath(os.path.expanduser(RESULTS_FILE))
output_dir_exp = os.path.abspath(os.path.expanduser(OUTPUT_DIR))


def initialize_results_file():
    """Initialize the results JSON file with empty lists for each distribution type."""
    results = {"lognormal": [], "normal": [], "uniform": []}
    os.makedirs(os.path.dirname(results_file_exp), exist_ok=True)
    with open(results_file_exp, "w") as f:
        json.dump(results, f)


def generate_config(
    exp_id: int,
    is_3d: bool,
    dist_type: str,
    mean: float = 0,
    std: float = 0,
    min_radius: float = 0,
    max_radius: float = 0,
    target_porosity: float = 0.1,
) -> str:
    """Generate configuration JSON file for a specific experiment."""
    # Create the distribution section based on distribution type
    if dist_type == "uniform":
        dist_section = {
            "size_distribution": {
                "type": "uniform",
                "min_radius": min_radius,
                "max_radius": max_radius,
            }
        }
    else:
        dist_section = {
            "size_distribution": {
                "type": dist_type,
                "mean": mean,
                "sigma": std,
                "min_radius": MIN_RADIUS_THRESHOLD,
                "max_radius": MAX_RADIUS_THRESHOLD,
            }
        }

    # Define domain size and resolution based on dimensions
    domain_size = [1.0, 1.0, 1.0] if is_3d else [1.0, 1.0]
    resolution = [100, 100, 100] if is_3d else [100, 100]

    # Combine all configuration parameters
    config = {
        "structure_type": "sphere_packing",
        "is_3d": is_3d,
        "domain_size": domain_size,
        "resolution": resolution,
        "target_porosity": target_porosity,
        "max_attempts": 1000,
        "batch_size": 100,
        "margin": 5e-3,
        "move_factor": 0.05,
        **dist_section,
    }

    # Ensure config directory exists
    os.makedirs(config_dir_exp, exist_ok=True)
    config_file = os.path.join(config_dir_exp, f"config_{exp_id}.json")

    with open(config_file, "w") as f:
        json.dump(config, f, indent=4)

    return config_file


def run_experiments(config_path: str) -> float:
    """Run experiment and return r_squared with real-time output."""

    # Get parent directory of script
    script_dir = os.path.dirname(main_script_exp)
    if not os.path.isdir(script_dir):
        raise NotADirectoryError(f"Invalid working directory: {script_dir}")

    # Construct the command to run the experiment with a flag to output r_squared
    cmd = [
        sys.executable,
        main_script_exp,
        "--config",
        config_path,
        "--number",
        str(NUMBER_OF_GENERATIONS),
        "--save-dist",
        "-o",
        os.path.abspath(output_dir_exp),
        "--output-r-squared",  # Flag to output r_squared
    ]

    r_squared = 0.0

    # Run in current terminal (existing implementation)
    try:
        # Use Popen to run the process and stream output in real-time
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            universal_newlines=True,
            cwd=script_dir,  # Set the working directory explicitly
        )

        # Ensure process.stdout is not None
        if process.stdout is None:
            raise RuntimeError("Could not create stdout pipe")

        # Stream output in real-time
        for line in iter(process.stdout.readline, ""):
            # Print the line to see all output
            print(line, end="")
            sys.stdout.flush()

            # Look for a specific r_squared marker
            if "r_squared:" in line:
                try:
                    # Extract the exact r_squared value
                    r_squared = float(line.split("r_squared:")[1].strip())
                except (IndexError, ValueError):
                    print("Warning: Could not parse r_squared", file=sys.stderr)

        # Wait for the process to complete
        process.wait()

        # Check if the process was successful
        if process.returncode != 0:
            print(
                f"Process failed with return code {process.returncode}", file=sys.stderr
            )
            r_squared = 0.0

        return r_squared

    except Exception as e:
        print(f"Error running experiment: {e}", file=sys.stderr)
        return 0.0
    finally:
        # Ensure the process is terminated
        if "process" in locals() and process is not None and process.stdout is not None:
            process.stdout.close()
            process.terminate()


def add_results(
    dist_type: str,
    exp_id: int,
    NUMBER_OF_GENERATIONS: int,
    is_3d: bool,
    mean: float = 0,
    std: float = 0,
    min_radius: float = 0,
    max_radius: float = 0,
    target_porosity: float = 0.1,
    r_squared: float = 0.0,
):
    """Add results to the results JSON file."""
    # Read the existing results
    with open(results_file_exp, "r") as f:
        results = json.load(f)

    # Create the result entry based on distribution type
    if dist_type == "uniform":
        result_entry = {
            "experiment_id": exp_id,
            "number_of_generations": NUMBER_OF_GENERATIONS,
            "is_3d": is_3d,
            "porosity": target_porosity,
            "min_radius": min_radius,
            "max_radius": max_radius,
            "r_squared": r_squared,
        }
        results["uniform"].append(result_entry)
    else:
        result_entry = {
            "experiment_id": exp_id,
            "number_of_generations": NUMBER_OF_GENERATIONS,
            "is_3d": is_3d,
            "porosity": target_porosity,
            "mean": mean,
            "sigma": std,
            "r_squared": r_squared,
        }
        results[dist_type].append(result_entry)

    # Write back to the results file
    with open(results_file_exp, "w") as f:
        json.dump(results, f, indent=2)

    print(f"Added result for experiment {exp_id}", file=sys.stderr)


def main():
    # Initialize results file
    initialize_results_file()

    # Main experiment loop
    exp_id = 1
    for is_3d in DIMENSIONS:
        for dist_type in DIST_TYPES:
            for target_porosity in POROSITIES:
                if dist_type == "uniform":
                    for min_radius in MIN_RADII_UNIFORM:
                        for max_radius in MAX_RADII_UNIFORM:
                            if min_radius >= max_radius:
                                pass
                            else:
                                config_file = generate_config(
                                    exp_id,
                                    is_3d,
                                    dist_type,
                                    min_radius=min_radius,
                                    max_radius=max_radius,
                                    target_porosity=target_porosity,
                                )
                                # Replace this with your actual r_squared calculation method
                                r_squared = run_experiments(config_file)
                                add_results(
                                    dist_type,
                                    exp_id,
                                    NUMBER_OF_GENERATIONS,
                                    is_3d,
                                    min_radius=min_radius,
                                    max_radius=max_radius,
                                    target_porosity=target_porosity,
                                    r_squared=r_squared,
                                )
                                exp_id += 1
                else:
                    for mean in MEANS:
                        for std in STDS:
                            config_file = generate_config(
                                exp_id,
                                is_3d,
                                dist_type,
                                mean=mean,
                                std=std,
                                target_porosity=target_porosity,
                            )
                            # Replace this with your actual r_squared calculation method
                            r_squared = run_experiments(config_file)
                            add_results(
                                dist_type,
                                exp_id,
                                NUMBER_OF_GENERATIONS,
                                is_3d,
                                mean=mean,
                                std=std,
                                target_porosity=target_porosity,
                                r_squared=r_squared,
                            )
                            exp_id += 1


if __name__ == "__main__":
    main()
