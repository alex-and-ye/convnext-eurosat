"""
EuroSAT dataset loader for preprocessed 13-channel multispectral imagery.

Loads cached .npy files (224x224x13) and applies normalization using
per-channel mean/std computed from the training set.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import torch
from torch.utils.data import Dataset


class EuroSATDataset(Dataset):
    """
    PyTorch Dataset for EuroSAT 13-channel multispectral imagery.

    Args:
        csv_path: Path to train.csv, validation.csv, or test.csv
        processed_root: Directory containing cached .npy files
        stats_path: Path to normalization_stats_train.json
        transform: Optional transform to apply (e.g., augmentation)
        return_filename: If True, return (image, label, filename) instead of (image, label)

    CSV format:
        Filename,Label,ClassName
        AnnualCrop/AnnualCrop_1.tif,0,AnnualCrop

    Cached files:
        processed_root/AnnualCrop/AnnualCrop_1.npy (shape: 224x224x13, dtype: float32)

    Normalization stats:
        {
            "mean": [ch0_mean, ch1_mean, ..., ch12_mean],
            "std": [ch0_std, ch1_std, ..., ch12_std]
        }
    """

    def __init__(
        self,
        csv_path: Path | str,
        processed_root: Path | str,
        stats_path: Path | str,
        transform: Optional[Callable] = None,
        return_filename: bool = False,
    ):
        self.csv_path = Path(csv_path)
        self.processed_root = Path(processed_root)
        self.stats_path = Path(stats_path)
        self.transform = transform
        self.return_filename = return_filename

        # Load split CSV
        self.samples = self._load_csv()

        # Load normalization statistics
        self.mean, self.std = self._load_stats()

        # Create class mapping
        self.classes = sorted(set(s["class_name"] for s in self.samples))
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}

    def _load_csv(self) -> list[dict]:
        """Load CSV file and return list of sample dictionaries."""
        samples = []
        with open(self.csv_path, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            required_cols = {"Filename", "Label", "ClassName"}
            if reader.fieldnames is None or not required_cols.issubset(set(reader.fieldnames)):
                raise ValueError(
                    f"{self.csv_path} must contain columns {sorted(required_cols)}. "
                    f"Found: {reader.fieldnames}"
                )

            for row in reader:
                samples.append({
                    "filename": row["Filename"],
                    "label": int(row["Label"]),
                    "class_name": row["ClassName"],
                })

        if len(samples) == 0:
            raise ValueError(f"No samples found in {self.csv_path}")

        return samples

    def _load_stats(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Load normalization statistics from JSON file."""
        with open(self.stats_path, "r", encoding="utf-8") as f:
            stats = json.load(f)

        mean = torch.tensor(stats["mean"], dtype=torch.float32)
        std = torch.tensor(stats["std"], dtype=torch.float32)

        if mean.shape != (13,) or std.shape != (13,):
            raise ValueError(
                f"Expected mean and std to have shape (13,), "
                f"got mean={mean.shape}, std={std.shape}"
            )

        return mean, std

    def _load_numpy_image(self, filename: str) -> np.ndarray:
        """Load cached .npy file for given filename."""
        # Convert .tif path to .npy path
        npy_path = (self.processed_root / filename).with_suffix(".npy")

        if not npy_path.exists():
            raise FileNotFoundError(
                f"Cached file not found: {npy_path}. "
                f"Did you run scripts/preprocess_dataset.py?"
            )

        arr = np.load(npy_path)  # Shape: (224, 224, 13)

        if arr.shape != (224, 224, 13):
            raise ValueError(
                f"Expected shape (224, 224, 13), got {arr.shape} for {npy_path}"
            )

        return arr

    def _normalize(self, image: torch.Tensor) -> torch.Tensor:
        """
        Apply per-channel normalization.

        Args:
            image: Tensor of shape (C, H, W)

        Returns:
            Normalized tensor of shape (C, H, W)
        """
        # Reshape mean and std for broadcasting: (13,) -> (13, 1, 1)
        mean = self.mean.view(-1, 1, 1)
        std = self.std.view(-1, 1, 1)

        return (image - mean) / (std + 1e-8)  # Add epsilon to avoid division by zero

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int] | tuple[torch.Tensor, int, str]:
        """
        Get a single sample.

        Returns:
            If return_filename=False: (image, label)
                - image: Tensor of shape (13, 224, 224), normalized
                - label: int (0-9)
            If return_filename=True: (image, label, filename)
        """
        sample = self.samples[idx]
        filename = sample["filename"]
        label = sample["label"]

        # Load image as numpy array (H, W, C)
        image_np = self._load_numpy_image(filename)

        # Convert to torch tensor and rearrange to (C, H, W)
        image = torch.from_numpy(image_np).permute(2, 0, 1)  # (13, 224, 224)

        # Apply normalization
        image = self._normalize(image)

        # Apply transforms if provided (e.g., augmentation)
        if self.transform is not None:
            image = self.transform(image)

        if self.return_filename:
            return image, label, filename
        return image, label

    def get_class_distribution(self) -> dict[str, int]:
        """Return class distribution in the dataset."""
        distribution = {}
        for sample in self.samples:
            class_name = sample["class_name"]
            distribution[class_name] = distribution.get(class_name, 0) + 1
        return distribution


def create_dataloaders(
    data_root: Path | str,
    splits_dir: Path | str,
    processed_dir: Path | str,
    stats_path: Path | str,
    batch_size: int,
    num_workers: int = 4,
    train_transform: Optional[Callable] = None,
    val_transform: Optional[Callable] = None,
) -> tuple[torch.utils.data.DataLoader, torch.utils.data.DataLoader, torch.utils.data.DataLoader]:
    """
    Create train, validation, and test dataloaders.

    Args:
        data_root: Root data directory
        splits_dir: Directory containing train.csv, validation.csv, test.csv
        processed_dir: Directory containing cached .npy files
        stats_path: Path to normalization_stats_train.json
        batch_size: Batch size for training
        num_workers: Number of data loading workers
        train_transform: Transform for training data (with augmentation)
        val_transform: Transform for validation/test data (no augmentation)

    Returns:
        (train_loader, val_loader, test_loader)
    """
    splits_dir = Path(splits_dir)
    processed_dir = Path(processed_dir)

    # Create datasets
    train_dataset = EuroSATDataset(
        csv_path=splits_dir / "train.csv",
        processed_root=processed_dir,
        stats_path=stats_path,
        transform=train_transform,
    )

    val_dataset = EuroSATDataset(
        csv_path=splits_dir / "validation.csv",
        processed_root=processed_dir,
        stats_path=stats_path,
        transform=val_transform,
    )

    test_dataset = EuroSATDataset(
        csv_path=splits_dir / "test.csv",
        processed_root=processed_dir,
        stats_path=stats_path,
        transform=val_transform,
    )

    # Create dataloaders
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )

    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    return train_loader, val_loader, test_loader
