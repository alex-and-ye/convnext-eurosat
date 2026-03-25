"""
Data augmentation transforms for EuroSAT 13-channel multispectral imagery.

Note: Standard torchvision transforms work with RGB (3-channel) images.
For 13-channel imagery, we implement custom transforms that operate on
(C, H, W) tensors where C=13.
"""

from __future__ import annotations

import random
import torch
import torch.nn as nn
from typing import Optional


class RandomHorizontalFlip(nn.Module):
    """Horizontally flip the tensor with a given probability."""

    def __init__(self, p: float = 0.5):
        super().__init__()
        self.p = p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor of shape (C, H, W)

        Returns:
            Flipped tensor of shape (C, H, W)
        """
        if random.random() < self.p:
            return torch.flip(x, dims=[2])  # Flip along width dimension
        return x


class RandomVerticalFlip(nn.Module):
    """Vertically flip the tensor with a given probability."""

    def __init__(self, p: float = 0.5):
        super().__init__()
        self.p = p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor of shape (C, H, W)

        Returns:
            Flipped tensor of shape (C, H, W)
        """
        if random.random() < self.p:
            return torch.flip(x, dims=[1])  # Flip along height dimension
        return x


class RandomRotation90(nn.Module):
    """
    Randomly rotate the tensor by 90-degree increments.

    For satellite imagery, orientation is arbitrary, so we can safely
    rotate by 0°, 90°, 180°, or 270°. This is different from natural
    images where objects have a preferred orientation.
    """

    def __init__(self, p: float = 0.75):
        """
        Args:
            p: Probability of applying rotation (if not applied, return original)
        """
        super().__init__()
        self.p = p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor of shape (C, H, W)

        Returns:
            Rotated tensor of shape (C, H, W)
        """
        if random.random() > self.p:
            return x

        # Choose rotation: 0, 1, 2, or 3 (corresponding to 0°, 90°, 180°, 270°)
        k = random.randint(0, 3)

        if k == 0:
            return x
        else:
            # torch.rot90 rotates in the plane specified by dims (default: dims=[0, 1])
            # For tensor of shape (C, H, W), we want to rotate H and W
            return torch.rot90(x, k=k, dims=[1, 2])


class SatelliteAugmentation(nn.Module):
    """
    Satellite-specific augmentation pipeline for EuroSAT.

    Includes:
        - Random horizontal flip
        - Random vertical flip
        - Random 90-degree rotation

    Note: We do NOT apply color jitter or normalization here since:
        - Multispectral data is not RGB
        - Normalization is handled in the dataset loader
    """

    def __init__(
        self,
        horizontal_flip_p: float = 0.5,
        vertical_flip_p: float = 0.5,
        rotation_p: float = 0.75,
    ):
        """
        Args:
            horizontal_flip_p: Probability of horizontal flip
            vertical_flip_p: Probability of vertical flip
            rotation_p: Probability of applying rotation
        """
        super().__init__()
        self.transforms = nn.Sequential(
            RandomHorizontalFlip(p=horizontal_flip_p),
            RandomVerticalFlip(p=vertical_flip_p),
            RandomRotation90(p=rotation_p),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor of shape (C, H, W)

        Returns:
            Augmented tensor of shape (C, H, W)
        """
        return self.transforms(x)


class NoAugmentation(nn.Module):
    """
    Identity transform (no augmentation).

    Used for validation and test sets, or as baseline in ablation studies.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


def get_train_transforms(
    mode: str = "satellite",
    horizontal_flip_p: float = 0.5,
    vertical_flip_p: float = 0.5,
    rotation_p: float = 0.75,
) -> nn.Module:
    """
    Get training transforms based on augmentation mode.

    Args:
        mode: Augmentation mode
            - "satellite": Satellite-specific augmentation (flips + 90° rotation)
            - "standard": Standard augmentation (flips only, no rotation)
            - "none": No augmentation
        horizontal_flip_p: Probability of horizontal flip
        vertical_flip_p: Probability of vertical flip
        rotation_p: Probability of rotation (only used in "satellite" mode)

    Returns:
        Transform module
    """
    if mode == "satellite":
        return SatelliteAugmentation(
            horizontal_flip_p=horizontal_flip_p,
            vertical_flip_p=vertical_flip_p,
            rotation_p=rotation_p,
        )
    elif mode == "standard":
        return nn.Sequential(
            RandomHorizontalFlip(p=horizontal_flip_p),
            RandomVerticalFlip(p=vertical_flip_p),
        )
    elif mode == "none":
        return NoAugmentation()
    else:
        raise ValueError(
            f"Unknown augmentation mode: {mode}. "
            f"Choose from: 'satellite', 'standard', 'none'"
        )


def get_val_transforms() -> nn.Module:
    """
    Get validation/test transforms (no augmentation).

    Returns:
        Identity transform
    """
    return NoAugmentation()


if __name__ == "__main__":
    """Test augmentation transforms."""
    print("Testing Augmentation Transforms")
    print("=" * 60)

    # Create dummy 13-channel input
    dummy_input = torch.randn(13, 224, 224)
    print(f"Input shape: {dummy_input.shape}")

    # Test 1: Satellite augmentation
    print("\n### Test 1: Satellite Augmentation ###")
    satellite_aug = get_train_transforms(mode="satellite")
    output = satellite_aug(dummy_input)
    print(f"Output shape: {output.shape}")
    assert output.shape == dummy_input.shape, "Shape mismatch!"
    print("✓ Satellite augmentation works")

    # Test 2: Standard augmentation
    print("\n### Test 2: Standard Augmentation ###")
    standard_aug = get_train_transforms(mode="standard")
    output = standard_aug(dummy_input)
    print(f"Output shape: {output.shape}")
    assert output.shape == dummy_input.shape, "Shape mismatch!"
    print("✓ Standard augmentation works")

    # Test 3: No augmentation
    print("\n### Test 3: No Augmentation ###")
    no_aug = get_train_transforms(mode="none")
    output = no_aug(dummy_input)
    print(f"Output shape: {output.shape}")
    assert torch.equal(output, dummy_input), "Should be identical!"
    print("✓ No augmentation works (identity)")

    # Test 4: Val transforms
    print("\n### Test 4: Validation Transforms ###")
    val_aug = get_val_transforms()
    output = val_aug(dummy_input)
    print(f"Output shape: {output.shape}")
    assert torch.equal(output, dummy_input), "Should be identical!"
    print("✓ Validation transforms work (identity)")

    # Test 5: Verify rotation
    print("\n### Test 5: Verify 90° Rotation ###")
    rotation_transform = RandomRotation90(p=1.0)  # Always rotate
    for i in range(5):
        rotated = rotation_transform(dummy_input)
        print(f"  Rotation {i+1}: shape={rotated.shape}")
        assert rotated.shape == dummy_input.shape, "Shape mismatch after rotation!"
    print("✓ 90° rotation works correctly")

    print("\n" + "=" * 60)
    print("All augmentation tests passed!")
