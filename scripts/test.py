#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.datasets.eurosat_all_bands import EuroSATAllBandsDataset  # noqa: E402
from src.models.convnext_tiny_eurosat import setup_convnext_tiny_eurosat  # noqa: E402


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    mixed_precision: bool,
    num_classes: int,
    max_batches: int = 0,
) -> dict[str, object]:
    model.eval()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    confusion = torch.zeros((num_classes, num_classes), dtype=torch.int64)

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

        preds = torch.argmax(logits, dim=1)
        batch_size = y.size(0)

        total_loss += float(loss.item()) * batch_size
        total_correct += int((preds == y).sum().item())
        total_samples += batch_size

        for target, pred in zip(y.view(-1), preds.view(-1)):
            confusion[int(target.item()), int(pred.item())] += 1

    avg_loss = total_loss / max(1, total_samples)
    avg_acc = total_correct / max(1, total_samples)

    per_class_accuracy: dict[str, float] = {}
    for i in range(num_classes):
        class_total = int(confusion[i, :].sum().item())
        class_correct = int(confusion[i, i].item())
        per_class_accuracy[str(i)] = (
            float(class_correct) / float(class_total) if class_total > 0 else 0.0
        )

    return {
        "loss": avg_loss,
        "accuracy": avg_acc,
        "num_samples": total_samples,
        "per_class_accuracy": per_class_accuracy,
        "confusion_matrix": confusion.tolist(),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate ConvNeXt-Tiny EuroSAT checkpoint on test split.")
    parser.add_argument("--splits-dir", type=Path, default=Path("data/splits"))
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed/cache_224"))
    parser.add_argument(
        "--stats-path",
        type=Path,
        default=Path("data/processed/normalization_stats_train.json"),
    )
    parser.add_argument(
        "--checkpoint-path",
        type=Path,
        default=Path("checkpoints/convnext_tiny/best.pt"),
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["train", "validation", "test"],
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--mixed-precision", action="store_true", default=True)
    parser.add_argument("--disable-mixed-precision", action="store_true")
    parser.add_argument("--limit-batches", type=int, default=0)
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("outputs/metrics/test_metrics.json"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.disable_mixed_precision:
        args.mixed_precision = False

    device = torch.device(
        "cuda" if args.device.startswith("cuda") and torch.cuda.is_available() else "cpu"
    )
    if device.type != "cuda":
        print("Warning: CUDA not available. Running on CPU.")
        args.mixed_precision = False

    if not args.stats_path.exists():
        raise FileNotFoundError(
            f"Normalization stats not found at {args.stats_path}. "
            "Run preprocessing first: python scripts/preprocess_dataset.py"
        )
    if not args.checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint_path}")

    split_csv = args.splits_dir / f"{args.split}.csv"
    if not split_csv.exists():
        raise FileNotFoundError(f"Split file not found: {split_csv}")

    with args.stats_path.open("r", encoding="utf-8") as f:
        stats = json.load(f)
    mean = stats["mean"]
    std = stats["std"]

    dataset = EuroSATAllBandsDataset(
        split_csv=split_csv,
        raw_dir=args.raw_dir,
        processed_dir=args.processed_dir,
        mean=mean,
        std=std,
        expected_channels=13,
        image_size=224,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )

    model, setup_summary = setup_convnext_tiny_eurosat(
        num_classes=10,
        in_chans=13,
        pretrained=False,
        device=str(device),
    )

    checkpoint = torch.load(args.checkpoint_path, map_location=device)
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing:
        print(f"Warning: missing keys when loading checkpoint: {len(missing)}")
    if unexpected:
        print(f"Warning: unexpected keys when loading checkpoint: {len(unexpected)}")

    criterion = nn.CrossEntropyLoss()
    results = evaluate(
        model=model,
        loader=loader,
        criterion=criterion,
        device=device,
        mixed_precision=args.mixed_precision,
        num_classes=10,
        max_batches=args.limit_batches,
    )

    print("Evaluation results:")
    print(json.dumps(results, indent=2))

    output = {
        "split": args.split,
        "device": str(device),
        "checkpoint_path": str(args.checkpoint_path),
        "model_setup": setup_summary,
        "metrics": results,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    with args.output_json.open("w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)
    print(f"Saved metrics to: {args.output_json}")


if __name__ == "__main__":
    main()
