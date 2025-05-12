import torch
import torch.nn as nn


class BenadyNN(nn.Module):
    def __init__(self, input_dim, n_n, beta=1.0, fixed_bias=True, bias_domain=(-1, 1)):
        super().__init__()
        self.input_dim = input_dim
        self.n_n = n_n
        self.beta = beta
        self.fixed_bias = fixed_bias

        self.weights = nn.Parameter(torch.empty(n_n, input_dim))
        nn.init.kaiming_uniform_(
            self.weights, a=5**0.5, mode="fan_in", nonlinearity="relu"
        )

        if fixed_bias:
            # uniformly spaced biases in the domain
            grid = (
                torch.linspace(bias_domain[0], bias_domain[1], n_n)
                .repeat(input_dim, 1)
                .T
            )
            self.biases = nn.Parameter(grid, requires_grad=False)
        else:
            self.biases = nn.Parameter(torch.randn(n_n, input_dim))

        self.softplus = nn.Softplus(beta=beta)

    def forward(self, x):
        if len(x.shape) == 1:
            # Reshape from [batch_size] to [batch_size, 1]
            x = x.unsqueeze(1)

        batch_size = x.shape[0]

        # x: [batch_size, input_dim], biases: [n_n, input_dim]
        # Result: [batch_size, n_n, input_dim]
        x_centered = x.unsqueeze(1) - self.biases.unsqueeze(0)

        # Calculate dot product for each neuron and each batch sample
        # x_centered: [batch_size, n_n, input_dim], weights: [n_n, input_dim]
        # We want result: [batch_size, n_n]
        # Reshape for batch matrix multiplication
        weights_expanded = self.weights.unsqueeze(0).expand(batch_size, -1, -1)

        # Element-wise multiplication and sum over input dimension
        # [batch_size, n_n, input_dim] * [batch_size, n_n, input_dim] -> [batch_size, n_n, input_dim]
        # Then sum over last dimension -> [batch_size, n_n]
        neuron_outputs = (x_centered * weights_expanded).sum(dim=2)

        # Apply softplus activation
        activated = self.softplus(neuron_outputs)

        # Sum neuron outputs for each sample, shape: [batch_size, 1]
        out = activated.sum(dim=1, keepdim=True)

        # Compute ψ(0) using a zero input
        zeros = torch.zeros_like(x)
        zeros_centered = zeros.unsqueeze(1) - self.biases.unsqueeze(0)
        zeros_neuron_outputs = (zeros_centered * weights_expanded[:1, :, :]).sum(dim=2)
        zeros_activated = self.softplus(zeros_neuron_outputs)
        psi_0 = zeros_activated.sum(dim=1, keepdim=True)

        return out - psi_0
