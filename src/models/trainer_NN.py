import torch
import torch.nn as nn
import numpy as np
from torch.optim.lr_scheduler import ReduceLROnPlateau
import time


class NNTrainer:
    def __init__(
        self,
        model: nn.Module,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-2,
        l1_weight: float = 1e-4,
        derivative_weight: float = 1.0,
        output_weight: float = 1.0,
        warmup_epochs: int = 5,
        patience_lr: int = 10,
        patience_stop: int = 30,
        lr_factor: float = 0.6667,  # Multiply by 2/3 when reducing
        device="cuda" if torch.cuda.is_available() else "cpu",
    ):
        """
        Trainer for the NN model with advanced features.

        Args:
            model: The NN model to train
            learning_rate: Initial learning rate
            weight_decay: Weight decay for AdamW
            l1_weight: Weight for L1 regularization
            derivative_weight: Weight for the derivative loss
            output_weight: Weight for the output loss
            warmup_epochs: Number of epochs for learning rate warmup
            patience_lr: Patience before reducing learning rate
            patience_stop: Patience before early stopping
            lr_factor: Factor to multiply learning rate by when reducing
            device: Device to run training on ('cuda' or 'cpu')
        """
        self.model = model
        self.device = device
        self.model.to(device)

        # Hyperparameters
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.l1_weight = l1_weight
        self.warmup_epochs = warmup_epochs
        self.patience_lr = patience_lr
        self.patience_stop = patience_stop
        self.lr_factor = lr_factor

        # Task weights
        self.derivative_weight = derivative_weight
        self.output_weight = output_weight
        self.task_weights = {"output": output_weight, "derivative": derivative_weight}

        # Initialize optimizer
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=learning_rate, weight_decay=weight_decay
        )

        # Learning rate scheduler
        self.scheduler = ReduceLROnPlateau(
            self.optimizer,
            mode="min",
            factor=lr_factor,
            patience=patience_lr,
            verbose=True,
        )

        # For early stopping
        self.best_loss = float("inf")
        self.no_improvement_count = 0

        # Task-specific loss tracking for balanced weighting
        self.task_losses = {"output": [], "derivative": []}

        # For logging and reporting
        self.train_losses = []
        self.val_losses = []

    def compute_l1_regularization(self):
        """Compute L1 regularization for the model weights"""
        l1_loss = 0
        for param in self.model.parameters():
            l1_loss += torch.sum(torch.abs(param))
        return self.l1_weight * l1_loss

    def compute_gradient(self, inputs, outputs):
        """
        Compute gradients of outputs with respect to inputs using autograd.

        Args:
            inputs: Input tensor with requires_grad=True
            outputs: Output tensor computed from inputs

        Returns:
            gradients: Tensor of doutput/dinput gradients
        """
        batch_size = inputs.size(0)
        input_dim = inputs.size(1)

        # Create empty tensor to store gradients
        gradients = torch.zeros(batch_size, input_dim, device=self.device)

        # For each sample in batch, compute gradient separately
        for i in range(batch_size):
            # Zero any previous gradients
            if inputs.grad is not None:
                inputs.grad.zero_()

            # Compute gradient of scalar output w.r.t input
            (grad,) = torch.autograd.grad(
                outputs=outputs[i],
                inputs=inputs,
                grad_outputs=torch.ones_like(outputs[i]),
                create_graph=True,
                retain_graph=True,
                only_inputs=True,
            )

            # Store gradient for this sample
            gradients[i] = grad[i]

        return gradients

    def gradient_loss(self, pred_grads, target_grads):
        """
        Compute loss between predicted and target gradients using Frobenius norm.

        Args:
            pred_grads: Predicted gradients
            target_grads: Target gradients

        Returns:
            loss: The Frobenius norm of the difference
        """
        # Compute Frobenius norm (or Euclidean norm for vectors)
        diff = pred_grads - target_grads
        loss = torch.linalg.matrix_norm(diff, p="fro", dim=1).mean()
        return loss

    def update_task_weights(self, current_losses):
        """
        Update task weights based on the relative magnitude of losses
        to achieve balanced multi-task learning.

        Args:
            current_losses: Dictionary with current loss values for each task
        """
        # Add current losses to history
        for task, loss in current_losses.items():
            self.task_losses[task].append(loss.item())

        # Use the average of recent losses (last 5 iterations) for each task
        window_size = min(5, len(self.task_losses["output"]))
        recent_losses = {
            task: np.mean(losses[-window_size:])
            for task, losses in self.task_losses.items()
        }

        # Compute relative magnitudes
        total_loss = sum(recent_losses.values())
        if total_loss > 0:
            # Inversely proportional to the loss magnitude
            # This gives higher weight to tasks with smaller losses
            inverse_weights = {
                task: 1.0 / (loss / total_loss) if loss > 0 else 1.0
                for task, loss in recent_losses.items()
            }

            # Normalize weights
            total_inverse = sum(inverse_weights.values())
            if total_inverse > 0:
                self.task_weights = {
                    task: weight / total_inverse * len(inverse_weights)
                    for task, weight in inverse_weights.items()
                }

    def get_warmup_lr(self, epoch):
        """Calculate the learning rate during warmup phase"""
        if epoch >= self.warmup_epochs:
            return self.learning_rate
        return self.learning_rate * ((epoch + 1) / self.warmup_epochs)

    def train_step(self, inputs, targets, target_grads=None):
        """
        Perform one training step.

        Args:
            inputs: Input tensor
            targets: Target output values
            target_grads: Target gradient values (optional)

        Returns:
            total_loss: The combined loss value
            losses: Dictionary of individual loss components
        """
        # Ensure inputs require gradients for computing derivatives
        inputs.requires_grad_(True)

        # Forward pass
        outputs = self.model(inputs)

        # Output loss
        output_loss = nn.MSELoss()(outputs, targets)

        # Initialize losses dictionary
        losses = {"output": output_loss}

        # Gradient loss if target gradients are provided
        if target_grads is not None:
            # Compute predicted gradients
            pred_grads = self.compute_gradient(inputs, outputs)
            derivative_loss = self.gradient_loss(pred_grads, target_grads)
            losses["derivative"] = derivative_loss

        # Apply task weights
        weighted_losses = {
            task: loss * self.task_weights.get(task, 1.0)
            for task, loss in losses.items()
        }

        # L1 regularization
        l1_reg = self.compute_l1_regularization()

        # Total loss
        total_loss = sum(weighted_losses.values()) + l1_reg

        return total_loss, losses

    def train_epoch(self, train_loader):
        """
        Train for one epoch.

        Args:
            train_loader: DataLoader with training data

        Returns:
            avg_loss: Average loss for the epoch
        """
        self.model.train()
        total_loss = 0

        for batch_idx, batch in enumerate(train_loader):
            # Unpack batch data
            if len(batch) == 3:  # With target gradients
                inputs, targets, target_grads = [item.to(self.device) for item in batch]
            else:  # Without target gradients
                inputs, targets = [item.to(self.device) for item in batch]
                target_grads = None

            # Zero the gradients
            self.optimizer.zero_grad()

            # Forward and backward pass
            loss, component_losses = self.train_step(inputs, targets, target_grads)
            loss.backward()

            # Update weights
            self.optimizer.step()

            # Update loss tracking
            total_loss += loss.item()

            # Update task weights periodically (every 10 batches)
            if batch_idx % 10 == 0 and all(
                k in component_losses for k in self.task_weights
            ):
                self.update_task_weights(component_losses)

        avg_loss = total_loss / len(train_loader)
        self.train_losses.append(avg_loss)
        return avg_loss

    def validate(self, val_loader):
        """
        Validate the model.

        Args:
            val_loader: DataLoader with validation data

        Returns:
            avg_loss: Average validation loss
        """
        self.model.eval()
        total_loss = 0

        with torch.no_grad():
            for batch in val_loader:
                # Unpack batch data
                if len(batch) == 3:  # With target gradients
                    inputs, targets, target_grads = [
                        item.to(self.device) for item in batch
                    ]
                else:  # Without target gradients
                    inputs, targets = [item.to(self.device) for item in batch]
                    target_grads = None

                # Need gradients for derivative calculation
                inputs.requires_grad_(True)

                # Forward pass only
                outputs = self.model(inputs)

                # Output loss
                output_loss = nn.MSELoss()(outputs, targets)
                loss = output_loss * self.task_weights.get("output", 1.0)

                # Add gradient loss if applicable
                if target_grads is not None:
                    pred_grads = self.compute_gradient(inputs, outputs)
                    derivative_loss = self.gradient_loss(pred_grads, target_grads)
                    loss += derivative_loss * self.task_weights.get("derivative", 1.0)

                total_loss += loss.item()

        avg_loss = total_loss / len(val_loader)
        self.val_losses.append(avg_loss)
        return avg_loss

    def train(self, train_loader, val_loader, epochs=100):
        """
        Train the model for the specified number of epochs.

        Args:
            train_loader: DataLoader with training data
            val_loader: DataLoader with validation data
            epochs: Number of epochs to train for

        Returns:
            training_history: Dictionary with training history
        """
        print(f"Training on {self.device}")
        start_time = time.time()

        for epoch in range(epochs):
            # Apply learning rate warmup
            if epoch < self.warmup_epochs:
                lr = self.get_warmup_lr(epoch)
                for param_group in self.optimizer.param_groups:
                    param_group["lr"] = lr

            # Train and validate
            train_loss = self.train_epoch(train_loader)
            val_loss = self.validate(val_loader)

            # Update learning rate scheduler
            self.scheduler.step(val_loss)

            # Check for early stopping
            if val_loss < self.best_loss:
                self.best_loss = val_loss
                self.no_improvement_count = 0
                # Save best model
                torch.save(self.model.state_dict(), "best_model.pt")
            else:
                self.no_improvement_count += 1
                if self.no_improvement_count >= self.patience_stop:
                    print(f"Early stopping at epoch {epoch}")
                    break

            # Print progress
            current_lr = self.optimizer.param_groups[0]["lr"]
            print(
                f"Epoch {epoch + 1}/{epochs} | "
                f"Train Loss: {train_loss:.6f} | "
                f"Val Loss: {val_loss:.6f} | "
                f"LR: {current_lr:.6f} | "
                f"Task Weights: {self.task_weights}"
            )

        # Calculate training time
        training_time = time.time() - start_time
        print(f"Training completed in {training_time:.2f} seconds")

        # Load best model
        self.model.load_state_dict(torch.load("best_model.pt"))

        # Return training history
        history = {
            "train_loss": self.train_losses,
            "val_loss": self.val_losses,
            "task_weights": self.task_weights,
            "training_time": training_time,
        }

        return history
