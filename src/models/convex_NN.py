import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvexNN(nn.Module):
    def __init__(
        self,
        input_size: int = 9,
        n_n: int = 32,
        beta: float = 1.0,
        fixed_biases: bool = False,
        validity_domain: list = [-2.0, 2.0],
        normalize_inputs: bool = True,
        normalize_range: list = [-1.0, 1.0],
        normalize_before_bias: bool = True,
    ):
        """
        One-layer Neural Network with one-dimensional output (Benady, 2024)

        Args:
            input_size: Size of the input (9 for 3x3 tensor, 3 for isotropic invariants)
            n_n: Number of neurons in hidden layer
            beta: Parameter for softplus activation
            fixed_biases: Whether to use fixed biases (True) or learnable biases (False)
            validity_domain: Range for uniform distribution of fixed biases (min, max)
            normalize_inputs: Whether to normalize inputs
            normalize_range: Range for normalization (min, max)
            normalize_before_bias: Whether to normalize inputs before applying biases
        """

        super(ConvexNN, self).__init__()

        # Determine input dimension
        if input_size < 1:
            raise ValueError("Input size must be at least 1")
        elif input_size in [2, 3, 6, 9]:
            self.input_dim = input_size
        else:
            import warnings

            warnings.warn(
                "Input size is not standard. Proceed with caution. "
                "Standard sizes are 2, 3, 6, or 9 (for 3x3 tensors)."
            )
            self.input_dim = input_size

        # Store hyperparameters
        self.n_n = n_n
        self.beta = beta
        self.fixed_biases = fixed_biases
        self.normalize_inputs = normalize_inputs
        self.normalize_range = normalize_range
        self.normalize_before_bias = normalize_before_bias

        # For input normalization, we'll store stats (will be updated during training)
        if normalize_inputs:
            self.register_buffer("input_min", torch.zeros(self.input_dim))
            self.register_buffer("input_max", torch.ones(self.input_dim))

        # Initialize weights (each neuron has a weight vector of size input_dim)
        self.weights = nn.Parameter(torch.Tensor(n_n, self.input_dim))

        # Initialize biases
        if fixed_biases:
            # Fixed biases uniformly distributed in validity domain as linspace
            # Note: not a parameter, won't be updated during training
            bias_values = (
                torch.linspace(*validity_domain, n_n)
                .unsqueeze(1)
                .repeat(1, self.input_dim)
            )
            self.register_buffer("biases", bias_values)
        else:
            # Learnable biases
            self.biases = nn.Parameter(torch.Tensor(n_n, self.input_dim))

        self.reset_parameters()

    def reset_parameters(self):
        # Initialize weights using Kaiming initialization for ReLU-like activations, like Softplus
        # Using fan_in mode as the default choice, it may be changed for fan_out if needed
        nn.init.kaiming_uniform_(self.weights, mode="fan_in", nonlinearity="relu")

        # Initialize learnable biases if used
        if not self.fixed_biases:
            nn.init.zeros_(self.biases)

    def normalize_input_tensor(self, x):
        """Normalize input to the specified range"""
        # Add a small epsilon to avoid too small denominators
        min_val, max_val = self.normalize_range
        return min_val + (max_val - min_val) * (x - self.input_min) / (
            self.input_max - self.input_min + 1e-8
        )

    def update_normalization_stats(self, x):
        """Update min/max statistics for input normalization"""
        with torch.no_grad():
            batch_min = torch.min(x, dim=0)[0]
            batch_max = torch.max(x, dim=0)[0]

            # Update using running min/max
            self.input_min = torch.min(self.input_min, batch_min)
            self.input_max = torch.max(self.input_max, batch_max)

    def forward(self, x):
        """
        Forward pass of the network.

        Args:
            x: Input tensor of shape [batch_size, input_dim] or [batch_size, h, w]
               if provided as a higher dimensional tensor, will be flattened

        Returns:
            Scalar output (free energy)
        """
        # Handle different input shapes
        original_shape = x.shape
        if len(original_shape) > 2:
            # Flatten if input is multi-dimensional (like 3x3 tensor)
            x = x.reshape(original_shape[0], -1)

        # Verify input dimension
        if x.shape[1] != self.input_dim:
            raise ValueError(
                f"Input has {x.shape[1]} features, but model expected {self.input_dim}"
            )

        # Update normalization stats if in training mode
        if self.training and self.normalize_inputs:
            self.update_normalization_stats(x)

        # Apply normalization if needed (before bias subtraction)
        if self.normalize_inputs and self.normalize_before_bias:
            x = self.normalize_input_tensor(x)

        # Expand dimensions for broadcasting
        # x shape: [batch_size, 1, input_dim]
        x_expanded = x.unsqueeze(1)

        # Calculate (x - b)
        # Shape: [batch_size, n_n, input_dim]
        x_centered = x_expanded - self.biases

        # Apply normalization if needed (after bias subtraction)
        if self.normalize_inputs and not self.normalize_before_bias:
            # Need to normalize each centered version separately
            batch_size = x.size(0)
            x_centered = x_centered.view(batch_size * self.n_n, self.input_dim)
            x_centered = self.normalize_input_tensor(x_centered)
            x_centered = x_centered.view(batch_size, self.n_n, self.input_dim)

        # Calculate W·(x - b) for each sample in batch
        # Shape after matmul: [batch_size, n_n]
        weighted_inputs = torch.bmm(
            x_centered,
            self.weights.unsqueeze(0).expand(x.size(0), -1, -1).transpose(1, 2),
            ).squeeze(-1)

        # Apply softplus activation with beta parameter
        activations = F.softplus(weighted_inputs, beta=self.beta)

        # Sum all neuron outputs (no weights in this sum as per specification)
        output = torch.sum(activations, dim=1)

        return output


# Example usage
if __name__ == "__main__":
    # Create a model instance
    model = ConvexNN(input_size=9, n_n=16, beta=2.0, fixed_biases=True)

    # Create a sample batch of inputs (batch size = 4)
    sample_input = torch.randn(4, 9)  # Input vectors of size 9

    # Forward pass
    output = model(sample_input)
    print(f"Input shape: {sample_input.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Output values: {output}")

    # Example with 3x3 tensor input that gets flattened
    tensor_input = torch.randn(4, 3, 3)  # 4 samples of 3x3 tensors
    output = model(tensor_input)
    print(f"\nTensor input shape: {tensor_input.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Output values: {output}")

    # Example with custom size
    custom_model = ConvexNN(input_size=5, n_n=8)
    custom_input = torch.randn(3, 5)  # 3 samples of size 5
    output = custom_model(custom_input)
    print(f"\nCustom input shape: {custom_input.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Output values: {output}")
