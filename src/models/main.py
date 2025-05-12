import torch
import numpy as np
from torch.utils.data import DataLoader, TensorDataset, random_split
import matplotlib.pyplot as plt
from Benady_NN import BenadyNN
from NN_trainer import Trainer
from data_generation import toy_data


# def toy_data(n_samples=2000, input_dim=1):
#     X = np.random.uniform(-1, 1, (n_samples, input_dim))
#     y_grad = 2 * X  # gradient of the free energy
#     X = torch.tensor(X, dtype=torch.float32)
#     y_grad = torch.tensor(y_grad, dtype=torch.float32)
#     return X, y_grad


def plot_losses(train_losses, val_losses):
    plt.plot(train_losses, label="Train Loss")
    plt.plot(val_losses, label="Val Loss")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid()
    plt.show()


def main():
    input_dim = 1
    n_neurons = 10

    # X, y_grad = toy_data(n_samples=2000, input_dim=input_dim)
    X, y_grad = toy_data(
        data_size=2000,
        input_dim=input_dim,
        bias_domain=(-1, 1),
        a=1,
        dtype=torch.float32,
    )
    print(X, y_grad)
    dataset = TensorDataset(X, y_grad)
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_set, val_set = random_split(dataset, [train_size, val_size])
    train_loader = DataLoader(train_set, batch_size=50, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=50)

    model = BenadyNN(
        input_dim, n_neurons, beta=10, fixed_bias=True, bias_domain=(-1, 1)
    )

    # config = {
    #     "lr": 1e-3,
    #     "weight_decay": 1e-4,
    #     "epochs": 200,
    #     "patience_stop": 10,
    #     "patience_lr": 5,
    #     "l1": 1e-4,
    # }

    trainer = Trainer(model, l1=False, l1_weight=1e-7, patience_lr=5, patience_stop=15)
    train_losses, val_losses = trainer.train(
        train_loader, val_loader, epochs=1000, loss_fn="mse"
    )
    final_losses = trainer.compute_final_losses(val_loader)
    print(
        f"Final validation losses: \nmae : {final_losses['mae']:.6e} \nmse : {final_losses['mse']:.6e} \nmape : {final_losses['mape']:.6e} \nmspe : {final_losses['mspe']:.6e}"
    )
    plot_losses(train_losses, val_losses)

    # === Small test for psi(0) ≈ 0 ===
    with torch.no_grad():
        zero_input = torch.zeros(1, input_dim).to("cpu")
        zero_output = model(zero_input)
        zero_value = zero_output.item()
        print(f"psi(0) = {zero_value:.6e}")
        assert abs(zero_value) < 1e-6, (
            f"psi(0) test failed: got {zero_value:.6e}, expected ≈ 0"
        )
        print("psi(0) ≈ 0 — test passed!")


if __name__ == "__main__":
    main()
