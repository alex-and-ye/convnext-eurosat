#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.datasets.eurosat_all_bands import EuroSATAllBandsDataset  # noqa: E402
from src.models.convnext_tiny_eurosat import setup_convnext_tiny_eurosat  # noqa: E402


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_steps: int,
) -> LambdaLR:
    if total_steps <= 0:
        raise ValueError("total_steps must be > 0")
    warmup_steps = min(max(warmup_steps, 0), total_steps - 1)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return max(0.0, cosine)

    return LambdaLR(optimizer, lr_lambda=lr_lambda)


def accuracy_from_logits(logits: torch.Tensor, targets: torch.Tensor) -> float:
    preds = torch.argmax(logits, dim=1)
    correct = (preds == targets).sum().item()
    return float(correct) / float(targets.size(0))


def run_train_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: LambdaLR,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    mixed_precision: bool,
    max_batches: int = 0,
) -> tuple[float, float]:
    model.train()
    running_loss = 0.0
    running_correct = 0
    running_samples = 0

    for batch_idx, (x, y) in enumerate(loader):
        if max_batches > 0 and batch_idx >= max_batches:
            break

        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        autocast_ctx = (
            torch.amp.autocast(device_type="cuda", enabled=mixed_precision)
            if mixed_precision
            else nullcontext()
        )
        with autocast_ctx:
            logits = model(x)
            loss = criterion(logits, y)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        batch_size = y.size(0)
        running_loss += float(loss.item()) * batch_size
        running_correct += int((torch.argmax(logits, dim=1) == y).sum().item())
        running_samples += batch_size

    epoch_loss = running_loss / max(1, running_samples)
    epoch_acc = running_correct / max(1, running_samples)
    return epoch_loss, epoch_acc


@torch.no_grad()
def run_eval_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    mixed_precision: bool,
    max_batches: int = 0,
) -> tuple[float, float]:
    model.eval()
    running_loss = 0.0
    running_correct = 0
    running_samples = 0

    for batch_idx, (x, y) in enumerate(loader):
        if max_batches > 0 and batch_idx >= max_batches:
            break

        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        autocast_ctx = (
            torch.amp.autocast(device_type="cuda", enabled=mixed_precision)
            if mixed_precision
            else nullcontext()
        )
        with autocast_ctx:
            logits = model(x)
            loss = criterion(logits, y)

        batch_size = y.size(0)
        running_loss += float(loss.item()) * batch_size
        running_correct += int((torch.argmax(logits, dim=1) == y).sum().item())
        running_samples += batch_size

    epoch_loss = running_loss / max(1, running_samples)
    epoch_acc = running_correct / max(1, running_samples)
    return epoch_loss, epoch_acc


def save_checkpoint(
    checkpoint_path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: LambdaLR,
    epoch: int,
    best_val_acc: float,
) -> None:
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "best_val_acc": best_val_acc,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
        },
        checkpoint_path,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train ConvNeXt-Tiny on EuroSAT All Bands.")
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--splits-dir", type=Path, default=Path("data/splits"))
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed/cache_224"))
    parser.add_argument(
        "--stats-path",
        type=Path,
        default=Path("data/processed/normalization_stats_train.json"),
    )
    parser.add_argument("--checkpoints-dir", type=Path, default=Path("checkpoints/convnext_tiny"))

    # Requested hyperparameters
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--warmup-epochs", type=int, default=3)
    parser.add_argument("--early-stopping-patience", type=int, default=6)

    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--mixed-precision", action="store_true", default=True)
    parser.add_argument("--disable-mixed-precision", action="store_true")
    parser.add_argument("--limit-train-batches", type=int, default=0)
    parser.add_argument("--limit-val-batches", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.disable_mixed_precision:
        args.mixed_precision = False

    seed_everything(args.seed)

    device = torch.device(
        "cuda" if args.device.startswith("cuda") and torch.cuda.is_available() else "cpu"
    )
    if device.type != "cuda":
        print("Warning: CUDA not available. Running on CPU.")
        args.mixed_precision = False

    stats_path = args.stats_path
    if not stats_path.exists():
        raise FileNotFoundError(
            f"Normalization stats not found at {stats_path}. "
            "Run preprocessing first: python scripts/preprocess_dataset.py"
        )

    with stats_path.open("r", encoding="utf-8") as f:
        stats = json.load(f)
    mean = stats["mean"]
    std = stats["std"]

    train_csv = args.splits_dir / "train.csv"
    val_csv = args.splits_dir / "validation.csv"
    for p in (train_csv, val_csv):
        if not p.exists():
            raise FileNotFoundError(f"Missing split file: {p}")

    train_ds = EuroSATAllBandsDataset(
        split_csv=train_csv,
        raw_dir=args.raw_dir,
        processed_dir=args.processed_dir,
        mean=mean,
        std=std,
        expected_channels=13,
        image_size=224,
    )
    val_ds = EuroSATAllBandsDataset(
        split_csv=val_csv,
        raw_dir=args.raw_dir,
        processed_dir=args.processed_dir,
        mean=mean,
        std=std,
        expected_channels=13,
        image_size=224,
    )

    pin_memory = device.type == "cuda"

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )

    model, setup_summary = setup_convnext_tiny_eurosat(
        num_classes=10,
        in_chans=13,
        pretrained=True,
        device=str(device),
    )

    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    total_steps = args.epochs * max(1, len(train_loader))
    warmup_steps = args.warmup_epochs * max(1, len(train_loader))
    scheduler = build_scheduler(
        optimizer=optimizer,
        total_steps=total_steps,
        warmup_steps=warmup_steps,
    )

    scaler = torch.amp.GradScaler("cuda", enabled=args.mixed_precision)

    print("Training config:")
    print(
        json.dumps(
            {
                "optimizer": "AdamW",
                "learning_rate": args.learning_rate,
                "weight_decay": args.weight_decay,
                "batch_size": args.batch_size,
                "epochs": args.epochs,
                "scheduler": "cosine_with_warmup",
                "warmup_epochs": args.warmup_epochs,
                "loss_fn": "CrossEntropyLoss",
                "mixed_precision": args.mixed_precision,
                "early_stopping_patience": args.early_stopping_patience,
                "device": str(device),
                "train_batches_per_epoch": len(train_loader),
                "val_batches_per_epoch": len(val_loader),
                "model_setup": setup_summary,
            },
            indent=2,
        )
    )

    best_val_acc = -1.0
    best_epoch = -1
    epochs_without_improvement = 0
    best_ckpt_path = args.checkpoints_dir / "best.pt"
    last_ckpt_path = args.checkpoints_dir / "last.pt"

    history: list[dict[str, float | int]] = []

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = run_train_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            device=device,
            mixed_precision=args.mixed_precision,
            max_batches=args.limit_train_batches,
        )

        val_loss, val_acc = run_eval_epoch(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            mixed_precision=args.mixed_precision,
            max_batches=args.limit_val_batches,
        )

        current_lr = optimizer.param_groups[0]["lr"]
        print(
            f"Epoch {epoch:03d}/{args.epochs} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} | "
            f"lr={current_lr:.8f}"
        )

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": val_acc,
                "lr": float(current_lr),
            }
        )

        save_checkpoint(
            checkpoint_path=last_ckpt_path,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=epoch,
            best_val_acc=max(best_val_acc, val_acc),
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            epochs_without_improvement = 0
            save_checkpoint(
                checkpoint_path=best_ckpt_path,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                best_val_acc=best_val_acc,
            )
            print(f"  New best checkpoint saved: {best_ckpt_path} (val_acc={best_val_acc:.4f})")
        else:
            epochs_without_improvement += 1
            print(
                f"  No improvement for {epochs_without_improvement} epoch(s). "
                f"Best val_acc={best_val_acc:.4f} at epoch {best_epoch}."
            )

        if epochs_without_improvement >= args.early_stopping_patience:
            print(
                f"Early stopping triggered (patience={args.early_stopping_patience}). "
                f"Best epoch={best_epoch}, best val_acc={best_val_acc:.4f}."
            )
            break

    metrics_out = args.checkpoints_dir / "history.json"
    metrics_out.parent.mkdir(parents=True, exist_ok=True)
    with metrics_out.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "best_epoch": best_epoch,
                "best_val_acc": best_val_acc,
                "history": history,
            },
            f,
            indent=2,
        )
    print(f"Saved training history to: {metrics_out}")
    print(f"Best checkpoint: {best_ckpt_path}")


if __name__ == "__main__":
    main()
