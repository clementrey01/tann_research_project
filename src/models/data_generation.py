import torch
import numpy as np


# def toy_data(
#     a=1,
#     params_train_gaussian={"mu": 0, "sigma": 0},
#     params_test_gaussian={"mu": 0, "sigma": 0},
#     x_span_train=[-1, 1],
#     x_span_test=[-1, 1],
#     data_size=1000,
#     dtype=torch.float32,
# ):
#     # Generate x values
#     x_train_val = torch.linspace(
#         x_span_train[0], x_span_train[1], data_size, dtype=dtype
#     )
#     x_test = torch.linspace(x_span_test[0], x_span_test[1], data_size, dtype=dtype)

#     # Generate noise
#     train_noise = torch.normal(
#         mean=params_train_gaussian["mu"],
#         std=params_train_gaussian["sigma"],
#         size=(data_size,),
#     )
#     test_noise = torch.normal(
#         mean=params_test_gaussian["mu"],
#         std=params_test_gaussian["sigma"],
#         size=(data_size,),
#     )

#     # Generate y values (here: gradient of free energy)
#     y_train_val = 2 * a * x_train_val + train_noise
#     y_test = 2 * a * x_test + test_noise

#     # Convert x to (N,1) shape like the model expects
#     x_train_val = x_train_val.unsqueeze(1)
#     x_test = x_test.unsqueeze(1)

#     ## Computing the free energy

#     # Flatten to 1D
#     x_flat = x_train_val.squeeze()
#     y_flat = y_train_val.squeeze()

#     # Compute dx (assuming sorted x)
#     dx = x_flat[1:] - x_flat[:-1]

#     # Use trapezoidal rule: ∫ f dx ≈ Σ 0.5*(f_i + f_{i+1})*dx
#     avg_grad = 0.5 * (y_flat[:-1] + y_flat[1:])
#     integral = torch.cumsum(avg_grad * dx, dim=0)
#     integral = integral - integral.min()  # Normalize to zero

#     # Pad with zero at the start to align sizes
#     psi = torch.cat([torch.tensor([0.0], dtype=integral.dtype), integral])

#     return x_train_val, y_train_val, x_test, y_test, psi


def toy_data(
    data_size=2000,
    input_dim=1,
    bias_domain=(-1, 1),
    a=1,
    dtype=torch.float32,
):
    """
    Generate toy data for testing the model.
    """
    # Generate x values
    X = np.random.uniform(bias_domain[0], bias_domain[1], (data_size, input_dim))
    y_grad = a * X  # gradient of the free energy
    X = torch.tensor(X, dtype=torch.float32)
    y_grad = torch.tensor(y_grad, dtype=torch.float32)
    return X, y_grad
