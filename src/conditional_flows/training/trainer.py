"""Training logic for conditional flows."""

import copy

import torch
import torch.optim as optim
from torch.utils.data import DataLoader


class Trainer:
    """
    Trainer for conditional normalizing flows.

    Args:
        model: The conditional flow model
        lr: Learning rate
        device: Device to train on ("cpu" or "cuda")
    """

    def __init__(
        self,
        model,
        lr: float = 1e-3,
        device: str | None = None,
    ):
        self.model = model
        self.lr = lr

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

        self.model.to(self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, patience=10, factor=0.5
        )

    def train(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader | None = None,
        epochs: int = 200,
        early_stopping_patience: int = 30,
        verbose: bool = True,
    ) -> dict:
        """
        Train the conditional flow model.

        Args:
            train_loader: DataLoader for training data
            val_loader: Optional DataLoader for validation data
            epochs: Number of training epochs
            early_stopping_patience: Stop if val loss doesn't improve for this many epochs
            verbose: Whether to print progress

        Returns:
            Dictionary with training history
        """
        train_losses = []
        val_losses = []

        # Early stopping state
        best_val_loss = float("inf")
        best_model_state = None
        patience_counter = 0
        best_epoch = 0

        if verbose:
            print(f"Training for {epochs} epochs on {self.device}...")
            print("Epoch | Train Loss | Val Loss  | Best")
            print("------|------------|-----------|------")

        for epoch in range(epochs):
            # Training
            self.model.train()
            epoch_loss = 0.0
            n_batches = 0

            for x, context in train_loader:
                x = x.to(self.device)
                context = context.to(self.device)

                self.optimizer.zero_grad()

                dist = self.model(context)
                log_prob = dist.log_prob(x)
                loss = -log_prob.mean()

                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.optimizer.step()

                epoch_loss += loss.item()
                n_batches += 1

            avg_train_loss = epoch_loss / n_batches
            train_losses.append(avg_train_loss)

            # Validation
            is_best = False
            if val_loader is not None:
                avg_val_loss = self._validate(val_loader)
                val_losses.append(avg_val_loss)
                self.scheduler.step(avg_val_loss)

                # Early stopping check
                if avg_val_loss < best_val_loss:
                    best_val_loss = avg_val_loss
                    best_model_state = copy.deepcopy(self.model.state_dict())
                    patience_counter = 0
                    best_epoch = epoch + 1
                    is_best = True
                else:
                    patience_counter += 1
            else:
                avg_val_loss = float("nan")
                self.scheduler.step(avg_train_loss)

            if verbose and ((epoch + 1) % 20 == 0 or epoch == 0):
                best_marker = "*" if is_best else ""
                print(f"{epoch+1:5d} | {avg_train_loss:10.4f} | {avg_val_loss:9.4f} | {best_marker}")

            # Early stopping
            if val_loader is not None and patience_counter >= early_stopping_patience:
                if verbose:
                    print(f"\nEarly stopping at epoch {epoch+1} (best: {best_epoch})")
                break

        # Restore best model
        if best_model_state is not None:
            self.model.load_state_dict(best_model_state)
            if verbose:
                print(f"Restored best model from epoch {best_epoch} (val_loss: {best_val_loss:.4f})")

        return {
            "train_losses": train_losses,
            "val_losses": val_losses,
            "best_epoch": best_epoch,
            "best_val_loss": best_val_loss,
            "stopped_early": patience_counter >= early_stopping_patience,
        }

    def _validate(self, val_loader: DataLoader) -> float:
        """Run validation and return average loss."""
        self.model.eval()
        val_loss = 0.0
        n_batches = 0

        with torch.no_grad():
            for x, context in val_loader:
                x = x.to(self.device)
                context = context.to(self.device)

                dist = self.model(context)
                log_prob = dist.log_prob(x)
                val_loss -= log_prob.mean().item()
                n_batches += 1

        return val_loss / n_batches
