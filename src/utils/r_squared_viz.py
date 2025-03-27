import json
import os
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

# Load results file
RESULTS_FILE = "~/tann-research-project/data/results/results.json"

# Parameters
distribution = "uniform"  # lognormal, normal, uniform
x_parameter = "porosity"
title = "R-Squared Analysis"


def plot_mean_r_squared(
    results_file: str,
    distribution: str,
    x_parameter: str,
    title: str | None = None,
    figsize: tuple = (10, 6),
) -> None:
    """
    Plot the mean R-squared values for a specific distribution.

    :param results_file: Path to the results JSON file
    :param distribution: Distribution type ('lognormal', 'normal', 'uniform')
    :param x_parameter: Parameter to plot on x-axis
        - 'min_radius', 'max_radius', 'porosity' for uniform distribution
        - 'mean', 'sigma', 'porosity' for lognormal and normal distributions
    :param title: Optional custom title for the plot
    :param figsize: Figure size
    :return: None
    """
    # Expand user path
    results_file = os.path.expanduser(results_file)

    # Read and validate the results file
    if not os.path.exists(results_file):
        raise FileNotFoundError(f"Results file not found: {results_file}")

    try:
        with open(results_file, "r") as f:
            results = json.load(f)
    except json.JSONDecodeError:
        raise ValueError(f"Error decoding JSON in file: {results_file}")

    # Extract data for the specified distribution
    dist_results = results.get(distribution, [])
    if not dist_results:
        raise ValueError(f"No data found for distribution: {distribution}")

    # Convert to DataFrame
    df = pd.DataFrame(dist_results)

    # Validate that x_parameter exists
    if x_parameter not in df.columns:
        raise ValueError(f"'{x_parameter}' not found in data columns: {df.columns}")

    # Define valid parameters per distribution
    valid_params = {
        "uniform": ["min_radius", "max_radius", "porosity"],
        "lognormal": ["mean", "sigma", "porosity"],
        "normal": ["mean", "sigma", "porosity"],
    }

    if x_parameter not in valid_params.get(distribution, []):
        raise ValueError(
            f"Invalid x_parameter '{x_parameter}' for {distribution} distribution. "
            f"Choose from {valid_params[distribution]}"
        )

    # Compute mean and standard deviation of r_squared per x_parameter
    df_grouped = (
        df.groupby(x_parameter)["r_squared"]
        .agg(mean_r2="mean", std_r2="std")  # Renamed columns
        .reset_index()
    )

    # Compute 95% confidence intervals
    df_grouped["ci"] = 1.96 * (
        df_grouped["std_r2"] / df_grouped["std_r2"].count() ** 0.5
    )

    # Create the figure
    sns.set_style("whitegrid")
    fig, ax = plt.subplots(figsize=figsize)

    # Line plot with error bars
    ax.errorbar(
        df_grouped[x_parameter],
        df_grouped["mean_r2"],
        yerr=df_grouped["ci"],
        fmt="-o",
        capsize=4,
        markersize=6,
        color="b",
        label="Mean R² with 95% CI",
    )

    # Title and labels
    ax.set_title(
        title
        or f"Mean R-Squared vs {x_parameter.title()} for {distribution.capitalize()} Distribution"
    )
    ax.set_xlabel(x_parameter.replace("_", " ").title())
    ax.set_ylabel("Mean R-Squared")

    # Improve grid and layout
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.7)
    plt.legend()
    plt.tight_layout()

    # Show figure
    plt.show()


plot_mean_r_squared(RESULTS_FILE, distribution, x_parameter, title)
