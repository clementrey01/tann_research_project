import torch
import numpy as np
from torch.utils.data import random_split, TensorDataset


def elas_1d(
    data_size=2000,
    bias_domain=(-1, 1),
    noise=False,
    noise_std=0.1,
    dtype=torch.float32,
):
    """
    Generate toy data for testing the model.
    """
    # Generate x values
    X = np.array([np.linspace(bias_domain[0], bias_domain[1], data_size)]).T
    y_grad = X

    if noise:
        # Add Gaussian noise to y_grad
        noise = np.random.normal(0, noise_std, y_grad.shape)
        y_grad = y_grad + noise
    X = torch.tensor(X, dtype=torch.float32)
    y_grad = torch.tensor(y_grad, dtype=torch.float32)
    return X, y_grad


# Parameters
data_size = 201
test_data_size = 401
dtype = torch.float32
validity_domain = (-1, 1)
validity_test_domain = (-2, 2)

n_neurons = 5
beta = 2
loss_fn = "mse"
n_epochs = 10000
batch_size = 20
patience_lr = 50
patience_stop = 150
fixed_bias = True
l1 = False
l1_weight = 1e-15

# Generate values

X_train_val, y_grad_train_val = elas_1d(
    data_size=data_size,
    bias_domain=validity_domain,
    dtype=dtype,
)
X_test, y_grad_test = elas_1d(
    data_size=data_size,
    bias_domain=validity_test_domain,
    dtype=dtype,
)
## Computing the free energy

# # Flatten to 1D
y_grad_train_val = -y_grad_train_val
y_grad_test = -y_grad_test
# sorting X and y_grad wrt X
x_flat, indices = torch.sort(X_train_val.squeeze())
x_test_flat = torch.sort(X_test.squeeze())[0]
y_flat = y_grad_train_val.squeeze()[indices]
# Compute dx (assuming sorted x)
dx = x_flat[1:] - x_flat[:-1]

# Use trapezoidal rule: ∫ f dx ≈ Σ 0.5*(f_i + f_{i+1})*dx
avg_grad = 0.5 * (y_flat[:-1] + y_flat[1:])
integral = torch.cumsum(avg_grad * dx, dim=0)
integral = integral - integral.max()  # Normalize to zero

# Pad with zero at the start to align sizes
psi = torch.cat([torch.tensor([0.0], dtype=integral.dtype), integral])

dataset = TensorDataset(X_train_val, y_grad_train_val)
train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size
train_set, val_set = random_split(dataset, [train_size, val_size])

print()
