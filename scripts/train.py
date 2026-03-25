#!/usr/bin/env python3
"""
Main training script for ConvNeXt on EuroSAT.

Usage:
    # Train baseline model
    python scripts/train.py --experiment baseline

    # Train from scratch (no pretrained weights)
    python scripts/train.py --experiment scratch

    # Train with frozen backbone
    python scripts/train.py --experiment frozen

    # Custom configuration
    python scripts/train.py --experiment custom --epochs 50 --batch-size 128 --lr 1e-4
"""

import argparse
import json
import random
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from configs.baseline_config import (
    Config,
    get_baseline_config,
    get_frozen_config,
    get_scratch_config,
)
from src.datasets.eurosat import create_dataloaders
from src.evaluation.metrics import evaluate_and_save_results
from src.models.convnext_eurosat import create_convnext_eurosat
from src.training.trainer import Trainer, create_optimizer, create_scheduler
from src.transforms.augmentation import get_train_transforms, get_val_transforms
from src.visualization.plots import create_all_visualizations


def set_seed(seed: int):
    """Set random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Train ConvNeXt on EuroSAT")

    # Experiment configuration
    parser.add_argument(
        "--experiment",
        type=str,
        default="baseline",
        choices=["baseline", "scratch", "frozen", "custom"],
        help="Experiment type",
    )

    # Training hyperparameters (override config)
    parser.add_argument("--epochs", type=int, help="Number of epochs")
    parser.add_argument("--batch-size", type=int, help="Batch size")
    parser.add_argument("--lr", type=float, help="Learning rate")
    parser.add_argument("--weight-decay", type=float, help="Weight decay")
    parser.add_argument(
        "--scheduler",
        type=str,
        choices=["cosine", "cosine_with_warmup", "step", "none"],
        help="Learning rate scheduler",
    )
    parser.add_argument("--warmup-epochs", type=int, help="Warmup epochs for cosine_with_warmup")

    # Model configuration
    parser.add_argument("--pretrained", action="store_true", help="Use pretrained weights")
    parser.add_argument("--no-pretrained", action="store_true", help="Don't use pretrained weights")
    parser.add_argument("--freeze-backbone", action="store_true", help="Freeze backbone")

    # Data configuration
    parser.add_argument("--data-root", type=str, help="Data root directory")
    parser.add_argument("--augmentation", type=str, choices=["satellite", "standard", "none"], help="Augmentation mode")

    # Training configuration
    parser.add_argument("--device", type=str, help="Device (cuda or cpu)")
    parser.add_argument("--num-workers", type=int, help="Number of data loading workers")
    parser.add_argument("--seed", type=int, help="Random seed")
    parser.add_argument("--no-amp", action="store_true", help="Disable mixed precision training")

    # Paths
    parser.add_argument("--checkpoint-dir", type=str, help="Checkpoint directory")
    parser.add_argument("--output-dir", type=str, help="Output directory")
    parser.add_argument(
        "--experiment-name",
        type=str,
        help="Override experiment name used for run naming and outputs",
    )

    # Resume training
    parser.add_argument("--resume", type=str, help="Resume from checkpoint")

    # Evaluation only
    parser.add_argument("--eval-only", action="store_true", help="Only evaluate, don't train")
    parser.add_argument("--eval-checkpoint", type=str, help="Checkpoint to evaluate")

    return parser.parse_args()


def get_config(args) -> Config:
    """Get configuration based on experiment type and arguments."""
    # Load base config
    if args.experiment == "baseline":
        config = get_baseline_config()
    elif args.experiment == "scratch":
        config = get_scratch_config()
    elif args.experiment == "frozen":
        config = get_frozen_config()
    else:  # custom
        config = Config()

    # Override with command line arguments
    if args.epochs is not None:
        config.training.num_epochs = args.epochs

    if args.batch_size is not None:
        config.data.batch_size = args.batch_size

    if args.lr is not None:
        config.optimizer.learning_rate = args.lr

    if args.weight_decay is not None:
        config.optimizer.weight_decay = args.weight_decay

    if args.scheduler is not None:
        config.scheduler.scheduler = args.scheduler

    if args.warmup_epochs is not None:
        config.scheduler.warmup_epochs = args.warmup_epochs

    if args.pretrained:
        config.model.pretrained = True

    if args.no_pretrained:
        config.model.pretrained = False

    if args.freeze_backbone:
        config.model.freeze_backbone = True

    if args.data_root is not None:
        config.data.data_root = Path(args.data_root)

    if args.augmentation is not None:
        config.data.augmentation_mode = args.augmentation

    if args.device is not None:
        config.training.device = args.device

    if args.num_workers is not None:
        config.data.num_workers = args.num_workers

    if args.seed is not None:
        config.training.seed = args.seed

    if args.no_amp:
        config.training.use_amp = False

    if args.checkpoint_dir is not None:
        config.training.checkpoint_dir = Path(args.checkpoint_dir)

    if args.output_dir is not None:
        config.experiment.output_dir = Path(args.output_dir)

    if args.experiment_name is not None:
        config.experiment.experiment_name = args.experiment_name

    if config.scheduler.scheduler in {"cosine", "cosine_with_warmup"}:
        config.scheduler.T_max = config.training.num_epochs

    # Set run name with timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    config.experiment.run_name = f"{config.experiment.experiment_name}_{timestamp}"

    # Update checkpoint dir with experiment name
    config.training.checkpoint_dir = config.training.checkpoint_dir / config.experiment.run_name

    return config


def main():
    """Main training function."""
    # Parse arguments
    args = parse_args()

    # Get configuration
    config = get_config(args)

    # Set random seed
    set_seed(config.training.seed)

    # Print configuration
    print(f"\n{'='*60}")
    print(f"ConvNeXt EuroSAT Training")
    print(f"{'='*60}")
    print(f"Experiment: {config.experiment.experiment_name}")
    print(f"Run name: {config.experiment.run_name}")
    print(f"Device: {config.training.device}")
    print(f"Seed: {config.training.seed}")
    print(f"{'='*60}\n")

    # Check device availability
    if config.training.device == "cuda" and not torch.cuda.is_available():
        print("[WARN] CUDA not available, falling back to CPU")
        config.training.device = "cpu"

    # Create transforms
    train_transform = get_train_transforms(
        mode=config.data.augmentation_mode,
        horizontal_flip_p=config.data.horizontal_flip_p,
        vertical_flip_p=config.data.vertical_flip_p,
        rotation_p=config.data.rotation_p,
    )
    val_transform = get_val_transforms()

    # Create dataloaders
    print("Loading datasets...")
    train_loader, val_loader, test_loader = create_dataloaders(
        data_root=config.data.data_root,
        splits_dir=config.data.splits_dir,
        processed_dir=config.data.processed_dir,
        stats_path=config.data.stats_path,
        batch_size=config.data.batch_size,
        num_workers=config.data.num_workers,
        train_transform=train_transform,
        val_transform=val_transform,
    )

    print(f"Train samples: {len(train_loader.dataset)}")
    print(f"Val samples: {len(val_loader.dataset)}")
    print(f"Test samples: {len(test_loader.dataset)}")

    # Get class names
    class_names = train_loader.dataset.classes

    # Create model
    print("\nCreating model...")
    model = create_convnext_eurosat(
        pretrained=config.model.pretrained,
        num_classes=config.model.num_classes,
        freeze_backbone=config.model.freeze_backbone,
        verbose=True,
    )

    # Create optimizer
    optimizer = create_optimizer(model, config.optimizer)

    # Create scheduler
    scheduler = create_scheduler(optimizer, config.scheduler)

    # Create loss function
    criterion = nn.CrossEntropyLoss()

    # Create trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        criterion=criterion,
        scheduler=scheduler,
        device=config.training.device,
        use_amp=config.training.use_amp,
        checkpoint_dir=config.training.checkpoint_dir,
        log_interval=config.training.log_interval,
        eval_interval=config.training.eval_interval,
    )

    # Resume from checkpoint if specified
    if args.resume is not None:
        trainer.load_checkpoint(args.resume)

    # Evaluation only mode
    if args.eval_only:
        if args.eval_checkpoint is not None:
            trainer.load_checkpoint(args.eval_checkpoint)

        print("\n=== Evaluation Mode ===\n")

        # Evaluate on test set
        output_dir = config.experiment.output_dir / "evaluation"
        results = evaluate_and_save_results(
            model=model,
            test_loader=test_loader,
            class_names=class_names,
            output_dir=output_dir,
            device=config.training.device,
            experiment_name=config.experiment.run_name,
        )

        # Create visualizations
        # Load training history if available
        history_path = config.training.checkpoint_dir / "training_history.json"
        if history_path.exists():
            with open(history_path, "r") as f:
                history = json.load(f)
        else:
            print("[WARN] Training history not found, skipping training curve plots")
            history = None

        if history is not None:
            create_all_visualizations(
                history=history,
                confusion_matrix=np.array(results["confusion_matrix"]),
                per_class_acc=results["per_class_accuracy"],
                class_names=class_names,
                output_dir=output_dir,
                experiment_name=config.experiment.run_name,
            )

        print(f"\nEvaluation complete! Results saved to: {output_dir}")
        return

    # Train model
    history = trainer.train(
        num_epochs=config.training.num_epochs,
        early_stopping_patience=config.training.early_stopping_patience,
        save_every_n_epochs=config.training.save_every_n_epochs,
    )

    # Evaluate on test set
    print("\n=== Final Evaluation on Test Set ===\n")

    # Load best model
    best_checkpoint = config.training.checkpoint_dir / "best_model.pth"
    if best_checkpoint.exists():
        trainer.load_checkpoint(best_checkpoint)

    output_dir = config.experiment.output_dir / config.experiment.run_name
    results = evaluate_and_save_results(
        model=model,
        test_loader=test_loader,
        class_names=class_names,
        output_dir=output_dir,
        device=config.training.device,
        experiment_name=config.experiment.run_name,
    )

    # Create visualizations
    create_all_visualizations(
        history=history,
        confusion_matrix=np.array(results["confusion_matrix"]),
        per_class_acc=results["per_class_accuracy"],
        class_names=class_names,
        output_dir=output_dir,
        experiment_name=config.experiment.run_name,
    )

    # Save final configuration
    config_path = output_dir / "config.json"
    with open(config_path, "w") as f:
        json.dump(config.to_dict(), f, indent=2, default=str)
    print(f"\nSaved configuration to: {config_path}")

    print(f"\n{'='*60}")
    print(f"Training Complete!")
    print(f"Results saved to: {output_dir}")
    print(f"Checkpoints saved to: {config.training.checkpoint_dir}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
