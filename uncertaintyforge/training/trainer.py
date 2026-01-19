"""
Training pipeline for ProbFM with evidence annealing.

Implements single-stage training with AdamW optimization,
cosine annealing learning rate schedule, and gradient clipping.

Author: Yash Sharma (connect@yashsharma.ai)
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Callable

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from torch.utils.data import DataLoader
from tqdm import tqdm

from uncertaintyforge.models.probfm import ProbFM
from uncertaintyforge.models.der_head import NIGOutput
from uncertaintyforge.losses.evidential import ProbFMLoss
from uncertaintyforge.utils.metrics import UncertaintyOutput, compute_uncertainty_metrics


@dataclass
class TrainingConfig:
    """Configuration for training."""
    # Optimization
    learning_rate: float = 1e-3
    weight_decay: float = 1e-3
    max_epochs: int = 50
    batch_size: int = 128
    gradient_clip_norm: float = 1.0

    # Learning rate schedule
    warmup_epochs: int = 5
    min_lr: float = 1e-6

    # Loss weights
    lambda_evd: float = 0.1
    lambda_coverage: float = 0.1
    target_coverage: float = 0.95

    # Evidence annealing
    annealing_epochs: int = 10

    # Early stopping
    patience: int = 10
    min_delta: float = 1e-4

    # Checkpointing
    checkpoint_dir: str | None = None
    save_best_only: bool = True

    # Device
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


@dataclass
class TrainingHistory:
    """Container for training history."""
    train_losses: List[float] = field(default_factory=list)
    val_losses: List[float] = field(default_factory=list)
    learning_rates: List[float] = field(default_factory=list)
    best_val_loss: float = float("inf")
    best_epoch: int = 0
    metrics_history: List[Dict] = field(default_factory=list)


class Trainer:
    """
    Trainer for ProbFM models.

    Implements:
    - AdamW optimization with gradient clipping
    - Cosine annealing with warm restarts
    - Evidence annealing for stable DER training
    - Early stopping with patience
    - Checkpoint saving
    """

    def __init__(
        self,
        model: ProbFM,
        config: TrainingConfig | None = None,
    ):
        """
        Initialize trainer.

        Args:
            model: ProbFM model to train
            config: Training configuration
        """
        self.model = model
        self.config = config or TrainingConfig()
        self.device = torch.device(self.config.device)

        self.model.to(self.device)

        # Loss function
        self.loss_fn = ProbFMLoss(
            lambda_evd=self.config.lambda_evd,
            lambda_coverage=self.config.lambda_coverage,
            target_coverage=self.config.target_coverage,
            annealing_steps=0,  # We'll handle annealing ourselves
        )

        # Optimizer
        self.optimizer = AdamW(
            self.model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )

        # Learning rate scheduler
        self.scheduler = CosineAnnealingWarmRestarts(
            self.optimizer,
            T_0=self.config.warmup_epochs,
            T_mult=2,
            eta_min=self.config.min_lr,
        )

        self.history = TrainingHistory()
        self._early_stop_counter = 0

    def _compute_annealing_coefficient(self, epoch: int) -> float:
        """Compute evidence annealing coefficient for current epoch."""
        if epoch >= self.config.annealing_epochs:
            return 1.0
        return epoch / self.config.annealing_epochs

    def train_epoch(
        self,
        train_loader: DataLoader,
        epoch: int,
    ) -> Tuple[float, Dict]:
        """
        Train for one epoch.

        Args:
            train_loader: Training data loader
            epoch: Current epoch number

        Returns:
            Tuple of (average_loss, loss_components)
        """
        self.model.train()

        total_loss = 0.0
        loss_components = {}
        n_batches = 0

        # Set annealing coefficient
        annealing_coef = self._compute_annealing_coefficient(epoch)
        self.loss_fn.evidential_loss.set_annealing_coefficient(annealing_coef)

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}", leave=False)

        for batch in pbar:
            if len(batch) == 2:
                x, y = batch
                x, y = x.to(self.device), y.to(self.device)
            else:
                x, y, _ = batch  # MultiAssetDataset
                x, y = x.to(self.device), y.to(self.device)

            self.optimizer.zero_grad()

            # Forward pass
            output: NIGOutput = self.model(x)

            # Compute loss
            loss, loss_dict = self.loss_fn(output, y)

            # Backward pass
            loss.backward()

            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                self.config.gradient_clip_norm,
            )

            self.optimizer.step()
            self.loss_fn.step()

            total_loss += loss.item()
            n_batches += 1

            # Accumulate loss components
            for k, v in loss_dict.items():
                loss_components[k] = loss_components.get(k, 0) + v

            pbar.set_postfix(loss=loss.item())

        # Average losses
        avg_loss = total_loss / n_batches
        for k in loss_components:
            loss_components[k] /= n_batches

        return avg_loss, loss_components

    @torch.no_grad()
    def validate(
        self,
        val_loader: DataLoader,
    ) -> Tuple[float, Dict, UncertaintyOutput]:
        """
        Validate model on validation set.

        Args:
            val_loader: Validation data loader

        Returns:
            Tuple of (average_loss, loss_components, uncertainty_output)
        """
        self.model.eval()

        total_loss = 0.0
        loss_components = {}
        n_batches = 0

        all_predictions = []
        all_actuals = []
        all_aleatoric = []
        all_epistemic = []
        all_total_std = []
        all_ci_lower = []
        all_ci_upper = []

        for batch in val_loader:
            if len(batch) == 2:
                x, y = batch
                x, y = x.to(self.device), y.to(self.device)
            else:
                x, y, _ = batch
                x, y = x.to(self.device), y.to(self.device)

            output: NIGOutput = self.model(x)
            loss, loss_dict = self.loss_fn(output, y)

            total_loss += loss.item()
            n_batches += 1

            for k, v in loss_dict.items():
                loss_components[k] = loss_components.get(k, 0) + v

            # Collect predictions and uncertainties
            ci_lower, ci_upper = output.get_confidence_interval(
                self.config.target_coverage
            )

            all_predictions.append(output.mu.cpu().numpy())
            all_actuals.append(y.cpu().numpy())
            all_aleatoric.append(output.aleatoric.cpu().numpy())
            all_epistemic.append(output.epistemic.cpu().numpy())
            all_total_std.append(torch.sqrt(output.total_variance).cpu().numpy())
            all_ci_lower.append(ci_lower.cpu().numpy())
            all_ci_upper.append(ci_upper.cpu().numpy())

        avg_loss = total_loss / n_batches
        for k in loss_components:
            loss_components[k] /= n_batches

        uncertainty_output = UncertaintyOutput(
            predictions=np.concatenate(all_predictions),
            actuals=np.concatenate(all_actuals),
            aleatoric=np.concatenate(all_aleatoric),
            epistemic=np.concatenate(all_epistemic),
            total_std=np.concatenate(all_total_std),
            ci_lower=np.concatenate(all_ci_lower),
            ci_upper=np.concatenate(all_ci_upper),
        )

        return avg_loss, loss_components, uncertainty_output

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader | None = None,
        callbacks: List[Callable] | None = None,
    ) -> TrainingHistory:
        """
        Train the model.

        Args:
            train_loader: Training data loader
            val_loader: Validation data loader (optional)
            callbacks: List of callback functions called after each epoch

        Returns:
            TrainingHistory object
        """
        print(f"Training on {self.device}")
        print(f"Model parameters: {self.model.num_parameters:,}")

        for epoch in range(self.config.max_epochs):
            start_time = time.time()

            # Train
            train_loss, train_components = self.train_epoch(train_loader, epoch)
            self.history.train_losses.append(train_loss)
            self.history.learning_rates.append(self.optimizer.param_groups[0]["lr"])

            # Validate
            if val_loader is not None:
                val_loss, val_components, val_output = self.validate(val_loader)
                self.history.val_losses.append(val_loss)

                # Compute metrics
                metrics = compute_uncertainty_metrics(val_output)
                metrics["train_loss"] = train_loss
                metrics["val_loss"] = val_loss
                self.history.metrics_history.append(metrics)

                # Check for improvement
                if val_loss < self.history.best_val_loss - self.config.min_delta:
                    self.history.best_val_loss = val_loss
                    self.history.best_epoch = epoch
                    self._early_stop_counter = 0

                    # Save checkpoint
                    if self.config.checkpoint_dir:
                        self._save_checkpoint(epoch, val_loss)
                else:
                    self._early_stop_counter += 1

                elapsed = time.time() - start_time
                print(
                    f"Epoch {epoch+1}/{self.config.max_epochs} | "
                    f"Train: {train_loss:.4f} | Val: {val_loss:.4f} | "
                    f"PICP: {metrics.get('picp_95', 0):.2%} | "
                    f"RMSE: {metrics.get('rmse', 0):.4f} | "
                    f"Time: {elapsed:.1f}s"
                )

                # Early stopping
                if self._early_stop_counter >= self.config.patience:
                    print(f"Early stopping at epoch {epoch+1}")
                    break
            else:
                elapsed = time.time() - start_time
                print(
                    f"Epoch {epoch+1}/{self.config.max_epochs} | "
                    f"Train: {train_loss:.4f} | "
                    f"Time: {elapsed:.1f}s"
                )

            # Update learning rate
            self.scheduler.step()

            # Run callbacks
            if callbacks:
                for callback in callbacks:
                    callback(epoch, self.history)

        print(f"\nTraining complete. Best val loss: {self.history.best_val_loss:.4f} "
              f"at epoch {self.history.best_epoch + 1}")

        return self.history

    def _save_checkpoint(self, epoch: int, val_loss: float):
        """Save model checkpoint."""
        if self.config.checkpoint_dir is None:
            return

        checkpoint_dir = Path(self.config.checkpoint_dir)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        checkpoint = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "val_loss": val_loss,
            "config": self.config,
        }

        path = checkpoint_dir / "best_model.pt"
        torch.save(checkpoint, path)

    def load_checkpoint(self, path: str):
        """Load model from checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        print(f"Loaded checkpoint from epoch {checkpoint['epoch']} "
              f"with val_loss {checkpoint['val_loss']:.4f}")


# Type hint fix
from typing import Tuple
