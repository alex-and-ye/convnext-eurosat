"""
Training configuration for ConvNeXt baseline on EuroSAT.

This configuration follows the hyperparameters outlined in the project proposal:
- Epochs: 30-50
- Batch size: 64-128
- Optimizer: AdamW with lower learning rate for fine-tuning
- Weight decay for regularization
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class DataConfig:
    """Data-related configuration."""

    # Paths
    data_root: Path = Path("data")
    splits_dir: Path = Path("data/splits")
    raw_dir: Path = Path("data/raw")
    processed_dir: Path = Path("data/processed/cache_224")
    stats_path: Path = Path("data/processed/normalization_stats_train.json")

    # DataLoader settings
    batch_size: int = 32
    num_workers: int = 8
    pin_memory: bool = True

    # Augmentation
    augmentation_mode: str = "satellite"  # "satellite", "standard", or "none"
    horizontal_flip_p: float = 0.5
    vertical_flip_p: float = 0.5
    rotation_p: float = 0.75


@dataclass
class ModelConfig:
    """Model architecture configuration."""

    # Model selection
    model_name: str = "convnext_tiny"
    num_classes: int = 10

    # Transfer learning settings
    pretrained: bool = True  # Load ImageNet-1K pretrained weights
    freeze_backbone: bool = False  # Set True for Ablation A1.3


@dataclass
class OptimizerConfig:
    """Optimizer configuration."""

    # Optimizer
    optimizer: str = "adamw"  # AdamW is standard for vision transformers
    learning_rate: float = 1e-4  # Lower LR for fine-tuning (typical: 1e-4 to 5e-4)
    weight_decay: float = 0.05  # Weight decay for regularization

    # AdamW-specific
    betas: tuple = (0.9, 0.999)
    eps: float = 1e-8


@dataclass
class SchedulerConfig:
    """Learning rate scheduler configuration."""

    # Scheduler type
    scheduler: str = "cosine_with_warmup"  # "cosine", "cosine_with_warmup", "step", or "none"

    # Cosine annealing
    T_max: Optional[int] = None  # Set to num_epochs, computed at runtime
    eta_min: float = 1e-6  # Minimum learning rate

    # Step scheduler (alternative)
    step_size: int = 10
    gamma: float = 0.1

    # Warmup
    warmup_epochs: int = 3  # Set to 5 for gradual warmup


@dataclass
class TrainingConfig:
    """Training loop configuration."""

    # Training duration
    num_epochs: int = 30  # Between 30-50 as proposed
    early_stopping_patience: int = 3  # Stop if no improvement for N epochs

    # Checkpointing
    checkpoint_dir: Path = Path("checkpoints")
    save_best_only: bool = True
    save_every_n_epochs: int = 5  # Save checkpoint every N epochs

    # Logging
    log_dir: Path = Path("experiments/logs")
    log_interval: int = 10  # Log every N batches
    eval_interval: int = 1  # Evaluate on val set every N epochs

    # Mixed precision training (recommended for faster training)
    use_amp: bool = True  # Automatic Mixed Precision

    # Random seed for reproducibility
    seed: int = 42

    # Device
    device: str = "cuda"  # "cuda" or "cpu"


@dataclass
class ExperimentConfig:
    """Experiment tracking configuration."""

    # Experiment metadata
    experiment_name: str = "baseline"
    run_name: Optional[str] = None  # Auto-generated if None
    output_dir: Path = Path("experiments")

    # Metrics to track
    metrics: list = field(default_factory=lambda: [
        "accuracy",
        "loss",
        "per_class_accuracy",
        "confusion_matrix",
    ])


@dataclass
class Config:
    """Complete training configuration."""

    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)

    def __post_init__(self):
        """Post-initialization validation and setup."""
        # Set T_max for cosine scheduler to num_epochs if not specified
        if (
            self.scheduler.scheduler in {"cosine", "cosine_with_warmup"}
            and self.scheduler.T_max is None
        ):
            self.scheduler.T_max = self.training.num_epochs

        # Convert string paths to Path objects
        for config in [self.data, self.training, self.experiment]:
            for key, value in config.__dict__.items():
                if isinstance(value, str) and ("dir" in key or "path" in key):
                    setattr(config, key, Path(value))

    def to_dict(self) -> dict:
        """Convert config to dictionary."""
        return {
            "data": self.data.__dict__,
            "model": self.model.__dict__,
            "optimizer": self.optimizer.__dict__,
            "scheduler": self.scheduler.__dict__,
            "training": self.training.__dict__,
            "experiment": self.experiment.__dict__,
        }


# Predefined configurations for different experiments

def get_baseline_config() -> Config:
    """
    Baseline configuration: Pretrained ConvNeXt with full fine-tuning.
    """
    return Config(
        model=ModelConfig(pretrained=True, freeze_backbone=False),
        experiment=ExperimentConfig(experiment_name="baseline"),
    )


def get_scratch_config() -> Config:
    """
    Train from scratch (Ablation A1.2): No pretrained weights.
    """
    return Config(
        model=ModelConfig(pretrained=False, freeze_backbone=False),
        optimizer=OptimizerConfig(learning_rate=1e-3),  # Higher LR for training from scratch
        training=TrainingConfig(num_epochs=50),  # May need more epochs
        experiment=ExperimentConfig(experiment_name="ablation_a1.2_scratch"),
    )


def get_frozen_config() -> Config:
    """
    Frozen backbone (Ablation A1.3): Train only classification head.
    """
    return Config(
        model=ModelConfig(pretrained=True, freeze_backbone=True),
        optimizer=OptimizerConfig(learning_rate=1e-3),  # Higher LR for training only head
        training=TrainingConfig(num_epochs=30),  # Fewer epochs needed
        experiment=ExperimentConfig(experiment_name="ablation_a1.3_frozen"),
    )


def get_no_augmentation_config() -> Config:
    """
    No augmentation (Ablation A2.1): Baseline without data augmentation.
    """
    return Config(
        data=DataConfig(augmentation_mode="none"),
        experiment=ExperimentConfig(experiment_name="ablation_a2.1_no_aug"),
    )


def get_standard_augmentation_config() -> Config:
    """
    Standard augmentation (Ablation A2.2): Only flips, no rotation.
    """
    return Config(
        data=DataConfig(augmentation_mode="standard"),
        experiment=ExperimentConfig(experiment_name="ablation_a2.2_standard_aug"),
    )


if __name__ == "__main__":
    """Test configuration creation."""
    print("Testing Configuration Setup")
    print("=" * 60)

    # Test baseline config
    print("\n### Baseline Config ###")
    config = get_baseline_config()
    print(f"Experiment: {config.experiment.experiment_name}")
    print(f"Pretrained: {config.model.pretrained}")
    print(f"Freeze backbone: {config.model.freeze_backbone}")
    print(f"Learning rate: {config.optimizer.learning_rate}")
    print(f"Epochs: {config.training.num_epochs}")
    print(f"Batch size: {config.data.batch_size}")
    print(f"Augmentation: {config.data.augmentation_mode}")

    # Test scratch config
    print("\n### Train from Scratch Config ###")
    config_scratch = get_scratch_config()
    print(f"Experiment: {config_scratch.experiment.experiment_name}")
    print(f"Pretrained: {config_scratch.model.pretrained}")
    print(f"Learning rate: {config_scratch.optimizer.learning_rate}")
    print(f"Epochs: {config_scratch.training.num_epochs}")

    # Test frozen config
    print("\n### Frozen Backbone Config ###")
    config_frozen = get_frozen_config()
    print(f"Experiment: {config_frozen.experiment.experiment_name}")
    print(f"Freeze backbone: {config_frozen.model.freeze_backbone}")
    print(f"Learning rate: {config_frozen.optimizer.learning_rate}")
    print(f"Epochs: {config_frozen.training.num_epochs}")

    print("\n" + "=" * 60)
    print("Configuration tests passed!")
