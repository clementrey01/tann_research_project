import sympy as sp
import numpy as np
from scipy.optimize import root_scalar
import matplotlib.pyplot as plt
import csv


class HyperelasticModel:
    def __init__(self, name, energy_expr):
        self.name = name
        self.energy_expr = energy_expr
        self._prepare_symbolic_quantities()

    def _prepare_symbolic_quantities(self):
        F11, F22, F33 = sp.symbols("F11 F22 F33", real=True, positive=True)
        mu, k = sp.symbols("mu lambda", real=True, positive=True)
        self.symbols = (F11, F22, F33, mu, k)

        F = sp.Matrix([[F11, 0, 0], [0, F22, 0], [0, 0, F33]])
        C = F.T * F
        J = F.det()
        I1 = C.trace()
        I2 = 0.5 * (I1**2 - (C * C).trace())
        I1_t = J ** (-2 / 3) * I1
        I2_t = J ** (-4 / 3) * I2
        # I3 = J**2

        W = self.energy_expr(F, C, J, I1_t, I2_t, mu, k)

        self.W = W
        P11 = sp.diff(self.W, F11)
        P22 = sp.diff(self.W, F22)
        P33 = sp.diff(self.W, F33)
        self.P = sp.Matrix([[P11, 0, 0], [0, P22, 0], [0, 0, P33]])
        self.sigma = (1 / J) * self.P * F.T

        self.W_func = sp.lambdify(self.symbols, W, "numpy")
        self.P_funcs = {
            (i, j): sp.lambdify(self.symbols, self.P[i, j], "numpy")
            for i in range(3)
            for j in range(3)
        }
        self.sigma_funcs = {
            (i, j): sp.lambdify(self.symbols, self.sigma[i, j], "numpy")
            for i in range(3)
            for j in range(3)
        }

    def find_F33(
        self, F11_val, F22_val, mu_val, k_val, F33_min=0.01, F33_max=3.0, n_points=100
    ):
        def objective(F33_val):
            return self.sigma_funcs[(2, 2)](F11_val, F22_val, F33_val, mu_val, k_val)

        F33_values = np.linspace(F33_min, F33_max, n_points)
        sigma_vals = [objective(F33) for F33 in F33_values]

        # Try to find a bracket [a, b] such that f(a)*f(b) < 0
        for i in range(len(sigma_vals) - 1):
            if np.isnan(sigma_vals[i]) or np.isnan(sigma_vals[i + 1]):
                continue
            if sigma_vals[i] * sigma_vals[i + 1] < 0:
                a = F33_values[i]
                b = F33_values[i + 1]
                result = root_scalar(objective, bracket=[a, b], method="brentq")
                return result.root if result.converged else None

        # No sign change found — root not bracketed
        return None

    def find_F22_uniaxial(self, F11_val, mu_val, k_val):
        def objective(F22_val):
            return self.sigma_funcs[(1, 1)](F11_val, F22_val, F22_val, mu_val, k_val)

        result = root_scalar(objective, bracket=[0.1, 2.0], method="brentq")
        return result.root if result.converged else None

    def evaluate(self, F11_val, F22_val, F33_val, mu_val, k_val):
        if F33_val is None or F33_val < 1e-3:
            return None
        sigma11 = self.sigma_funcs[(0, 0)](F11_val, F22_val, F33_val, mu_val, k_val)
        sigma22 = self.sigma_funcs[(1, 1)](F11_val, F22_val, F33_val, mu_val, k_val)
        sigma33 = self.sigma_funcs[(2, 2)](F11_val, F22_val, F33_val, mu_val, k_val)

        if not np.isfinite(sigma11) or not np.isfinite(sigma22):
            return None
        W = self.W_func(F11_val, F22_val, F33_val, mu_val, k_val)
        P11 = self.P_funcs[(0, 0)](F11_val, F22_val, F33_val, mu_val, k_val)
        P22 = self.P_funcs[(1, 1)](F11_val, F22_val, F33_val, mu_val, k_val)
        P33 = self.P_funcs[(2, 2)](F11_val, F22_val, F33_val, mu_val, k_val)
        return F11_val, F22_val, F33_val, sigma11, sigma22, sigma33, P11, P22, P33, W


def neo_hookean_energy(F, C, J, I1_t, I2_t, mu, k):
    return 0.5 * (I1_t - 3) + 1.5 * (J - 1) ** 2


def isihara_energy(F, C, J, I1_t, I2_t, mu, k):
    return 0.5 * (I1_t - 3) + (I2_t - 3) + (I1_t - 3) ** 2 + 1.5 * (J - 1) ** 2


def haines_wilson_energy(F, C, J, I1_t, I2_t, mu, k):
    return (
        0.5 * (I1_t - 3)
        + (I2_t - 3)
        + 0.7 * (I1_t - 3) * (I2_t - 3)
        + 0.2 * (I1_t - 3) ** 3
        + 1.5 * (J - 1) ** 2
    )


def gent_thomas_energy(F, C, J, I1_t, I2_t, mu, k):
    return 0.5 * (I1_t - 3) + sp.log(I2_t / 3) + 1.5 * (J - 1) ** 2


def arruda_boyce_energy(F, C, J, I1_t, I2_t, mu, k):
    Nc = 28
    ca = 3.7910
    lc = sp.sqrt(I1_t / 3)
    sNc = sp.sqrt(Nc)
    xc = lc / sNc

    bc = (
        xc
        * (3 - 1.00651 * xc**2 - 0.962251 * xc**4 + 1.47353 * xc**6 - 0.48953 * xc**8)
        / ((1 - xc) * (1 + 1.01524 * xc))
    )
    return (
        2.5 * sNc * (bc * lc - sNc * sp.log(sp.sinh(bc) / bc)) - ca + 1.5 * (J - 1) ** 2
    )


def ogden_energy(F, C, J, I1_t, I2_t, mu, k):
    l1 = F[0, 0] * J ** (-1 / 3)
    l2 = F[1, 1] * J ** (-1 / 3)
    l3 = F[2, 2] * J ** (-1 / 3)
    eta = 1.3

    return l1**eta + l2**eta + l3**eta - 3 + 1.5 * (J - 1) ** 2


models = [
    HyperelasticModel("Neo-Hookean", neo_hookean_energy),
    HyperelasticModel("Isihara", isihara_energy),
    HyperelasticModel("Haines-Wilson", haines_wilson_energy),
    HyperelasticModel("Gent-Thomas", gent_thomas_energy),
    HyperelasticModel("Ogden", ogden_energy),
    HyperelasticModel("Arruda-Boyce", arruda_boyce_energy),
]
# models = [
#     HyperelasticModel("Isihara", isihara_energy),
# ]
# models = [
#     HyperelasticModel("Ogden", ogden_energy),
# ]


def run_test(test_type="biaxial", export=True, viz=True):
    mu_val = 0.4
    k_val = 500.0

    # Sample uniformly in log-strain space
    log_strain_vals = np.linspace(-np.log(3), np.log(3), 201)
    # Convert to stretch (F11)
    F11_vals = np.exp(log_strain_vals)
    # F11_vals = np.linspace(0.2, 2.0, 200)

    for model in models:
        print(f"\nModel: {model.name} ({test_type})")
        data = []

        if test_type == "biaxial_surface":
            # Sample uniformly in log-strain space
            log_strain_vals = np.linspace(-np.log(3), np.log(3), 201)
            # Convert to stretch (F11)
            F22_vals = np.exp(log_strain_vals)
            # F22_vals = np.linspace(0.2, 2.0, len(F11_vals))  # Ensure same length
            # for F11_val, F22_val in zip(F11_vals, F22_vals):
            for F11_val in F11_vals:
                for F22_val in F22_vals:
                    F33_val = model.find_F33(
                        F11_val, F22_val, mu_val, k_val, F33_min=-10.0, F33_max=10.0
                    )
                    if F33_val is not None:
                        result = model.evaluate(
                            F11_val, F22_val, F33_val, mu_val, k_val
                        )
                        data.append(result)

        elif test_type == "biaxial_1D":
            F22_vals = np.linspace(0.2, 2.0, len(F11_vals))  # Ensure same length
            # for F11_val, F22_val in zip(F11_vals, F22_vals):
            for F11_val, F22_val in zip(F11_vals, F22_vals):
                F33_val = model.find_F33(
                    F11_val, F22_val, mu_val, k_val, F33_min=-10.0, F33_max=10.0
                )
                if F33_val is not None:
                    result = model.evaluate(F11_val, F22_val, F33_val, mu_val, k_val)
                    data.append(result)

        elif test_type == "uniaxial":
            for F11_val in F11_vals:
                F22_val = model.find_F22_uniaxial(F11_val, mu_val, k_val)
                if F22_val is not None:
                    result = model.evaluate(F11_val, F22_val, F22_val, mu_val, k_val)
                    data.append(result)

        for entry in data[:5]:
            print(
                f"F11 = {entry[0]:.3f}, F22 = {entry[1]:.3f}, F33 = {entry[2]:.3f}, σ11 = {entry[3]:.3f}, σ22 = {entry[4]:.3f}, σ33 = {entry[5]:.3f}, P11 = {entry[6]:.3f}, P22 = {entry[7]:.3f}, P33 = {entry[8]:.3f}, W = {entry[9]:.3f}"
            )
        if export:
            csv_file = f"{model.name}_{test_type}.csv"

            header = [
                "F11",
                "F22",
                "F33",
                "σ11",
                "σ22",
                "σ33",
                "P11",
                "P22",
                "P33",
                "W",
            ]

            # Write data to the CSV file
            with open(csv_file, mode="w", newline="") as file:
                writer = csv.writer(file)

                # Write the header
                writer.writerow(header)

                # Write the data rows
                for entry in data:
                    writer.writerow(entry)

            print(f"Data has been exported to {csv_file}")

        if viz:
            if test_type == "uniaxial" or test_type == "biaxial_1D":
                # Create a figure with two subplots
                fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 12))

                # First subplot: σ11 vs F11
                ax1.plot(
                    [np.log(e[0]) for e in data],
                    [e[3] for e in data],
                    label=f"{model.name}: σ11 vs F11",
                )
                ax1.set_xlabel("ln(F11)")
                ax1.set_ylabel("σ11")
                ax1.set_title(f"{test_type.capitalize()} Test: {model.name} σ11 vs F11")
                ax1.grid()
                ax1.legend()

                # Second subplot: W vs F11
                ax2.plot(
                    [np.log(e[0]) for e in data],
                    [e[9] for e in data],
                    label=f"{model.name}: W vs F11",
                )
                ax2.set_xlabel("ln(F11)")
                ax2.set_ylabel("W")
                ax2.set_title(
                    f"{test_type.capitalize()} Test: {model.name} Energy vs F11"
                )
                ax2.grid()
                ax2.legend()

                # Adjust layout to prevent overlap
                plt.tight_layout()
                plt.show()

            elif test_type == "biaxial_surface":
                data_valid = [e for e in data if e is not None and np.isfinite(e[7])]

                F11_grid = np.array([np.log(e[0]) for e in data_valid])
                F22_grid = np.array([np.log(e[1]) for e in data_valid])
                sigma11_grid = np.array([e[2] for e in data_valid])
                W_grid = np.array([e[9] for e in data_valid])
                fig = plt.figure(figsize=(10, 6))

                ax1 = fig.add_subplot(121, projection="3d")
                ax1.plot_trisurf(
                    F11_grid,
                    F22_grid,
                    sigma11_grid,
                    cmap="viridis",
                    linewidth=0.2,
                )
                ax1.set_xlabel("ln(F11)")
                ax1.set_ylabel("ln(F22)")
                ax1.set_zlabel("σ11")
                ax1.set_title(
                    f"{test_type.capitalize()} Test: {model.name} σ11 Surface"
                )

                ax2 = fig.add_subplot(122, projection="3d")
                ax2.plot_trisurf(
                    F11_grid,
                    F22_grid,
                    W_grid,
                    cmap="viridis",
                    linewidth=0.2,
                )
                ax2.set_xlabel("F11")
                ax2.set_ylabel("F22")
                ax2.set_zlabel("W")
                ax2.set_title(f"{test_type.capitalize()} Test: {model.name} W Surface")
                plt.tight_layout()
                plt.show()


# Choose test type here: "uniaxial" or "biaxial"
# run_test(test_type="uniaxial", export=True, viz=False)
# run_test(test_type="biaxial_1D", export=True, viz=False)
run_test(test_type="biaxial_surface", export=False, viz=True)
