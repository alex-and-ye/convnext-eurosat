"""
Training pipeline for ConvNeXt on EuroSAT.

Includes:
- Training loop with loss computation and backpropagation
- Validation loop
- Checkpointing and early stopping
- Mixed precision training (AMP)
- Learning rate scheduling
- Metrics tracking and logging
"""

from __future__ import annotations

import json
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm


class Trainer:
    """
    Trainer class for ConvNeXt on EuroSAT.

    Features:
        - Automatic mixed precision training
        - Learning rate scheduling
        - Early stopping
        - Checkpoint management
        - Metrics tracking
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        optimizer: torch.optim.Optimizer,
        criterion: nn.Module,
        scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
        device: str = "cuda",
        use_amp: bool = True,
        checkpoint_dir: Path = Path("checkpoints"),
        log_interval: int = 10,
        eval_interval: int = 1,
    ):
        """
        Args:
            model: ConvNeXt model
            train_loader: Training data loader
            val_loader: Validation data loader
            optimizer: Optimizer (e.g., AdamW)
            criterion: Loss function (e.g., CrossEntropyLoss)
            scheduler: Learning rate scheduler (optional)
            device: Device to train on ('cuda' or 'cpu')
            use_amp: Use automatic mixed precision
            checkpoint_dir: Directory to save checkpoints
            log_interval: Log every N batches
            eval_interval: Evaluate on val set every N epochs
        """
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.criterion = criterion
        self.scheduler = scheduler
        self.device = device
        self.use_amp = use_amp
        self.checkpoint_dir = Path(checkpoint_dir)
        self.log_interval = log_interval
        self.eval_interval = eval_interval
        self.amp_device_type = "cuda" if str(device).startswith("cuda") else "cpu"
        self.amp_enabled = use_amp and self.amp_device_type == "cuda"

        # Create checkpoint directory
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        # Mixed precision scaler
        self.scaler = (
            torch.amp.GradScaler("cuda", enabled=self.amp_enabled)
            if self.amp_enabled
            else None
        )

        # Training state
        self.current_epoch = 0
        self.global_step = 0
        self.best_val_acc = 0.0
        self.best_epoch = 0

        # History tracking
        self.history = {
            "train_loss": [],
            "train_acc": [],
            "val_loss": [],
            "val_acc": [],
            "learning_rate": [],
        }

    def train_epoch(self) -> tuple[float, float]:
        """
        Train for one epoch.

        Returns:
            (avg_loss, avg_accuracy)
        """
        self.model.train()

        total_loss = 0.0
        correct = 0
        total = 0

        pbar = tqdm(self.train_loader, desc=f"Epoch {self.current_epoch + 1} [Train]")

        for batch_idx, (images, labels) in enumerate(pbar):
            images = images.to(self.device)
            labels = labels.to(self.device)

            # Zero gradients
            self.optimizer.zero_grad()

            # Forward pass with mixed precision
            if self.amp_enabled:
                with torch.amp.autocast(device_type=self.amp_device_type):
                    outputs = self.model(images)
                    loss = self.criterion(outputs, labels)

                # Backward pass with gradient scaling
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                # Standard training
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                loss.backward()
                self.optimizer.step()

            # Compute accuracy
            _, predicted = outputs.max(1)
            correct += predicted.eq(labels).sum().item()
            total += labels.size(0)

            # Update metrics
            total_loss += loss.item()
            self.global_step += 1

            # Update progress bar
            if batch_idx % self.log_interval == 0:
                current_acc = 100.0 * correct / total
                current_loss = total_loss / (batch_idx + 1)
                pbar.set_postfix({
                    "loss": f"{current_loss:.4f}",
                    "acc": f"{current_acc:.2f}%",
                })

        # Compute epoch metrics
        avg_loss = total_loss / len(self.train_loader)
        avg_acc = 100.0 * correct / total

        return avg_loss, avg_acc

    @torch.no_grad()
    def validate(self) -> tuple[float, float]:
        """
        Validate on validation set.

        Returns:
            (avg_loss, avg_accuracy)
        """
        self.model.eval()

        total_loss = 0.0
        correct = 0
        total = 0

        pbar = tqdm(self.val_loader, desc=f"Epoch {self.current_epoch + 1} [Val]")

        for batch_idx, (images, labels) in enumerate(pbar):
            images = images.to(self.device)
            labels = labels.to(self.device)

            # Forward pass
            autocast_context = (
                torch.amp.autocast(device_type=self.amp_device_type)
                if self.amp_enabled
                else nullcontext()
            )
            with autocast_context:
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)

            # Compute accuracy
            _, predicted = outputs.max(1)
            correct += predicted.eq(labels).sum().item()
            total += labels.size(0)

            # Update metrics
            total_loss += loss.item()

            # Update progress bar
            current_acc = 100.0 * correct / total
            current_loss = total_loss / (batch_idx + 1)
            pbar.set_postfix({
                "loss": f"{current_loss:.4f}",
                "acc": f"{current_acc:.2f}%",
            })

        # Compute validation metrics
        avg_loss = total_loss / len(self.val_loader)
        avg_acc = 100.0 * correct / total

        return avg_loss, avg_acc

    def save_checkpoint(
        self,
        filename: str,
        is_best: bool = False,
        additional_info: Optional[dict] = None,
    ):
        """
        Save model checkpoint.

        Args:
            filename: Checkpoint filename
            is_best: Whether this is the best model so far
            additional_info: Additional information to save in checkpoint
        """
        checkpoint = {
            "epoch": self.current_epoch,
            "global_step": self.global_step,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "best_val_acc": self.best_val_acc,
            "best_epoch": self.best_epoch,
            "history": self.history,
        }

        if self.scheduler is not None:
            checkpoint["scheduler_state_dict"] = self.scheduler.state_dict()

        if self.scaler is not None:
            checkpoint["scaler_state_dict"] = self.scaler.state_dict()

        if additional_info is not None:
            checkpoint.update(additional_info)

        # Save checkpoint
        checkpoint_path = self.checkpoint_dir / filename
        torch.save(checkpoint, checkpoint_path)
        print(f"Saved checkpoint: {checkpoint_path}")

        # Save best model
        if is_best:
            best_path = self.checkpoint_dir / "best_model.pth"
            torch.save(checkpoint, best_path)
            print(f"Saved best model: {best_path}")

    def load_checkpoint(self, checkpoint_path: Path | str):
        """
        Load model checkpoint.

        Args:
            checkpoint_path: Path to checkpoint file
        """
        checkpoint_path = Path(checkpoint_path)
        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.current_epoch = checkpoint["epoch"]
        self.global_step = checkpoint["global_step"]
        self.best_val_acc = checkpoint["best_val_acc"]
        self.best_epoch = checkpoint["best_epoch"]
        self.history = checkpoint["history"]

        if self.scheduler is not None and "scheduler_state_dict" in checkpoint:
            self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

        if self.scaler is not None and "scaler_state_dict" in checkpoint:
            self.scaler.load_state_dict(checkpoint["scaler_state_dict"])

        print(f"Loaded checkpoint from: {checkpoint_path}")
        print(f"Resuming from epoch {self.current_epoch}")

    def train(
        self,
        num_epochs: int,
        early_stopping_patience: int = 10,
        save_every_n_epochs: int = 5,
    ) -> dict:
        """
        Train the model for multiple epochs.

        Args:
            num_epochs: Number of epochs to train
            early_stopping_patience: Stop if no improvement for N epochs
            save_every_n_epochs: Save checkpoint every N epochs

        Returns:
            Training history dictionary
        """
        print(f"\n{'='*60}")
        print(f"Starting Training")
        print(f"{'='*60}")
        print(f"Device: {self.device}")
        print(f"Mixed precision: {self.use_amp}")
        print(f"Number of epochs: {num_epochs}")
        print(f"Train batches: {len(self.train_loader)}")
        print(f"Val batches: {len(self.val_loader)}")
        print(f"{'='*60}\n")

        # Early stopping counter
        epochs_without_improvement = 0

        # Training loop
        for epoch in range(num_epochs):
            self.current_epoch = epoch
            epoch_start_time = time.time()

            # Train one epoch
            train_loss, train_acc = self.train_epoch()

            # Validate
            if (epoch + 1) % self.eval_interval == 0:
                val_loss, val_acc = self.validate()
            else:
                val_loss, val_acc = float("nan"), float("nan")

            # Update learning rate
            if self.scheduler is not None:
                self.scheduler.step()
                current_lr = self.scheduler.get_last_lr()[0]
            else:
                current_lr = self.optimizer.param_groups[0]["lr"]

            # Record history
            self.history["train_loss"].append(train_loss)
            self.history["train_acc"].append(train_acc)
            self.history["val_loss"].append(val_loss)
            self.history["val_acc"].append(val_acc)
            self.history["learning_rate"].append(current_lr)

            # Epoch summary
            epoch_time = time.time() - epoch_start_time
            print(f"\nEpoch {epoch + 1}/{num_epochs} Summary:")
            print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
            print(f"  Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")
            print(f"  Learning Rate: {current_lr:.2e}")
            print(f"  Time: {epoch_time:.2f}s")

            # Check for improvement
            is_best = False
            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                self.best_epoch = epoch
                epochs_without_improvement = 0
                is_best = True
                print(f"  [OK] New best validation accuracy: {val_acc:.2f}%")
            else:
                epochs_without_improvement += 1
                print(f"  No improvement for {epochs_without_improvement} epoch(s)")

            # Save checkpoint
            if (epoch + 1) % save_every_n_epochs == 0 or is_best:
                checkpoint_name = f"checkpoint_epoch_{epoch + 1}.pth"
                self.save_checkpoint(checkpoint_name, is_best=is_best)

            # Early stopping
            if epochs_without_improvement >= early_stopping_patience:
                print(f"\n[WARN] Early stopping triggered after {early_stopping_patience} epochs without improvement")
                print(f"Best validation accuracy: {self.best_val_acc:.2f}% at epoch {self.best_epoch + 1}")
                break

        print(f"\n{'='*60}")
        print(f"Training Complete!")
        print(f"Best validation accuracy: {self.best_val_acc:.2f}% at epoch {self.best_epoch + 1}")
        print(f"{'='*60}\n")

        # Save final history
        history_path = self.checkpoint_dir / "training_history.json"
        with open(history_path, "w") as f:
            json.dump(self.history, f, indent=2)
        print(f"Saved training history: {history_path}")

        return self.history


def create_optimizer(model: nn.Module, config) -> torch.optim.Optimizer:
    """
    Create optimizer from configuration.

    Args:
        model: Model to optimize
        config: OptimizerConfig object

    Returns:
        Optimizer instance
    """
    if config.optimizer.lower() == "adamw":
        return torch.optim.AdamW(
            model.parameters(),
            lr=config.learning_rate,
            betas=config.betas,
            eps=config.eps,
            weight_decay=config.weight_decay,
        )
    elif config.optimizer.lower() == "adam":
        return torch.optim.Adam(
            model.parameters(),
            lr=config.learning_rate,
            betas=config.betas,
            eps=config.eps,
            weight_decay=config.weight_decay,
        )
    elif config.optimizer.lower() == "sgd":
        return torch.optim.SGD(
            model.parameters(),
            lr=config.learning_rate,
            momentum=0.9,
            weight_decay=config.weight_decay,
        )
    else:
        raise ValueError(f"Unknown optimizer: {config.optimizer}")


def create_scheduler(optimizer: torch.optim.Optimizer, config) -> Optional[torch.optim.lr_scheduler._LRScheduler]:
    """
    Create learning rate scheduler from configuration.

    Args:
        optimizer: Optimizer to schedule
        config: SchedulerConfig object

    Returns:
        Scheduler instance or None
    """
    if config.scheduler.lower() == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=config.T_max,
            eta_min=config.eta_min,
        )
    elif config.scheduler.lower() == "cosine_with_warmup":
        if config.T_max is None:
            raise ValueError("T_max must be set for cosine_with_warmup scheduler")
        if config.warmup_epochs < 0:
            raise ValueError("warmup_epochs must be >= 0")

        # For very short runs, reduce warmup so a cosine phase still exists.
        effective_warmup_epochs = min(config.warmup_epochs, max(config.T_max - 1, 0))

        warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
            optimizer,
            start_factor=0.1,
            end_factor=1.0,
            total_iters=max(effective_warmup_epochs, 1),
        )
        cosine_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(config.T_max - effective_warmup_epochs, 1),
            eta_min=config.eta_min,
        )

        if effective_warmup_epochs == 0:
            return cosine_scheduler

        return torch.optim.lr_scheduler.SequentialLR(
            optimizer,
            schedulers=[warmup_scheduler, cosine_scheduler],
            milestones=[effective_warmup_epochs],
        )
    elif config.scheduler.lower() == "step":
        return torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=config.step_size,
            gamma=config.gamma,
        )
    elif config.scheduler.lower() == "none":
        return None
    else:
        raise ValueError(f"Unknown scheduler: {config.scheduler}")
