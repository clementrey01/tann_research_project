import torch
import time
from torch.optim.lr_scheduler import ReduceLROnPlateau


class Trainer:
    def __init__(
        self,
        model,
        learning_rate=1e-3,
        weight_decay=1e-2,
        l1=True,
        l1_weight=1e-4,
        warmup_epochs=5,
        patience_lr=15,
        patience_stop=50,
        lr_factor=0.6667,
        device="cpu",
    ):
        self.model = model.to(device)
        self.device = device

        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.l1 = l1
        self.l1_weight = l1_weight
        self.warmup_epochs = warmup_epochs
        self.patience_lr = patience_lr
        self.patience_stop = patience_stop
        self.lr_factor = lr_factor

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=learning_rate, weight_decay=weight_decay
        )
        self.scheduler = ReduceLROnPlateau(
            self.optimizer,
            mode="min",
            factor=lr_factor,
            patience=patience_lr,
            verbose=True,
        )

        self.best_loss = float("inf")
        self.no_improvement_count = 0
        self.train_losses = []
        self.val_losses = []

    def compute_l1_regularization(self):
        if self.l1:
            l1_loss = 0
            for param in self.model.parameters():
                l1_loss += torch.sum(torch.abs(param))
            return self.l1_weight * l1_loss
        else:
            return 0

    def compute_gradient(self, inputs, outputs):
        grads = torch.autograd.grad(
            outputs=outputs,
            inputs=inputs,
            grad_outputs=torch.ones_like(outputs),
            create_graph=True,
            retain_graph=True,
            only_inputs=True,
        )[0]
        return grads

    def loss_fn(self, pred_grads, target_grads, loss_fn):
        if loss_fn == "mae":
            return torch.mean(torch.abs(pred_grads - target_grads))
        elif loss_fn == "mse":
            return torch.mean((pred_grads - target_grads) ** 2)
        elif loss_fn == "mape":
            return torch.mean(
                torch.abs((pred_grads - target_grads) / target_grads + 1e-8)
            )
        elif loss_fn == "mspe":
            return torch.mean(
                (pred_grads - target_grads) ** 2 / (target_grads**2 + 1e-8)
            )
        else:
            raise ValueError(f"Unknown loss function: {loss_fn}")

    def train_step(self, inputs, target_grads, loss_fn):
        inputs = inputs.clone().detach().requires_grad_(True)
        outputs = self.model(inputs)

        pred_grads = self.compute_gradient(inputs, outputs)

        grad_loss = self.loss_fn(pred_grads, target_grads, loss_fn)
        grad_loss = grad_loss / inputs.shape[0]

        l1_reg = self.compute_l1_regularization()

        total_loss = grad_loss + l1_reg
        return total_loss, grad_loss.item()

    def train_epoch(self, train_loader, loss_fn):
        self.model.train()

        total_loss = 0

        for inputs, target_grads in train_loader:
            inputs, target_grads = inputs.to(self.device), target_grads.to(self.device)

            self.optimizer.zero_grad()

            loss, _ = self.train_step(inputs, target_grads, loss_fn)
            loss.backward()

            self.optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        self.train_losses.append(avg_loss)

        return avg_loss

    def validate(self, val_loader, loss_fn):
        self.model.eval()

        total_loss = 0

        for inputs, target_grads in val_loader:
            inputs, target_grads = (
                inputs.to(self.device),
                target_grads.to(self.device),
            )
            inputs = inputs.clone().detach().requires_grad_(True)

            outputs = self.model(inputs)

            pred_grads = self.compute_gradient(inputs, outputs)
            grad_loss = self.loss_fn(pred_grads, target_grads, loss_fn)
            grad_loss = grad_loss / inputs.shape[0]

            l1_reg = self.compute_l1_regularization()
            loss = grad_loss + l1_reg
            total_loss += loss.item()

        avg_loss = total_loss / len(val_loader)
        self.val_losses.append(avg_loss)

        return avg_loss

    def train(self, train_loader, val_loader, epochs=1000, loss_fn="mae"):
        print(f"Training on {self.device}")

        start_time = time.time()

        for epoch in range(epochs):
            # Warmup phase
            if epoch < self.warmup_epochs:
                lr = self.learning_rate * (epoch + 1) / self.warmup_epochs
                for pg in self.optimizer.param_groups:
                    pg["lr"] = lr
            else:
                lr = self.optimizer.param_groups[0]["lr"]

            train_loss = self.train_epoch(train_loader, loss_fn)
            val_loss = self.validate(val_loader, loss_fn)

            if epoch >= self.warmup_epochs:
                prev_lr = self.optimizer.param_groups[0]["lr"]
                self.scheduler.step(val_loss)
                new_lr = self.optimizer.param_groups[0]["lr"]
                if new_lr < prev_lr:
                    print(f"LR reduced {prev_lr:.6f} → {new_lr:.6f}")

            # Early stopping only on validation loss improvement
            if val_loss < self.best_loss:
                print(
                    f"Validation loss improved: {self.best_loss:.6f} → {val_loss:.6f}"
                )
                self.best_loss = val_loss
                self.no_improvement_count = 0
                torch.save(self.model.state_dict(), "best_model.pt")
            else:
                self.no_improvement_count += 1
                if self.no_improvement_count >= self.patience_stop:
                    print(f"Early stopping at epoch {epoch + 1}")
                    break

            print(
                f"Epoch {epoch + 1}/{epochs} | Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f} | LR: {lr:.6f}"
            )

        elapsed = time.time() - start_time
        print(f"Training finished in {elapsed:.2f} seconds")
        self.model.load_state_dict(torch.load("best_model.pt"))
        return self.train_losses, self.val_losses

    def compute_final_losses(self, val_loader):
        self.model.eval()
        total_losses = {"mae": 0, "mse": 0, "mape": 0, "mspe": 0}

        for inputs, target_grads in val_loader:
            inputs, target_grads = (
                inputs.to(self.device),
                target_grads.to(self.device),
            )
            inputs = inputs.clone().detach().requires_grad_(True)

            outputs = self.model(inputs)

            pred_grads = self.compute_gradient(inputs, outputs)
            grad_losses = {
                "mae": self.loss_fn(pred_grads, target_grads, "mae") / inputs.shape[0],
                "mse": self.loss_fn(pred_grads, target_grads, "mse") / inputs.shape[0],
                "mape": self.loss_fn(pred_grads, target_grads, "mape")
                / inputs.shape[0],
                "mspe": self.loss_fn(pred_grads, target_grads, "mspe")
                / inputs.shape[0],
            }

            l1_reg = self.compute_l1_regularization()
            losses = {key: grad_loss + l1_reg for key, grad_loss in grad_losses.items()}

            for key, loss in losses.items():
                total_losses[key] += loss.item()
        for key in total_losses:
            total_losses[key] /= len(val_loader)

        return total_losses
