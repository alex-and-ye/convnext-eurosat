"""
ConvNeXt model adapted for EuroSAT 13-channel multispectral imagery.

This module provides:
1. Loading pretrained ConvNeXt-Tiny from timm (ImageNet-1K weights)
2. Modifying input layer: 3 RGB channels → 13 multispectral channels
3. Replacing classification head: 1000 classes → 10 EuroSAT classes

Weight initialization strategy for 13-channel input:
- Average RGB weights from pretrained 3-channel conv layer
- Replicate averaged weights across all 13 channels
- This preserves pretrained feature extraction knowledge
"""

from __future__ import annotations

import torch
import torch.nn as nn
import timm


def adapt_input_layer_to_13_channels(model: nn.Module, verbose: bool = True) -> nn.Module:
    """
    Modify first convolution layer to accept 13-channel input.

    Strategy (from proposal):
        1. Extract pretrained weights from first conv layer (shape: [C_out, 3, K, K])
        2. Average across the 3 RGB channels: [C_out, 3, K, K] → [C_out, 1, K, K]
        3. Replicate averaged weights 13 times: [C_out, 1, K, K] → [C_out, 13, K, K]

    Args:
        model: ConvNeXt model from timm
        verbose: Print adaptation details

    Returns:
        Modified model with 13-channel input layer
    """
    # Find the first convolution layer
    # In ConvNeXt, the first conv is typically named 'stem.0' or 'stem'
    first_conv = None
    first_conv_name = None

    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d) and module.in_channels == 3:
            first_conv = module
            first_conv_name = name
            break

    if first_conv is None:
        raise ValueError("Could not find first conv layer with 3 input channels")

    # Extract pretrained weights
    old_weight = first_conv.weight.data  # Shape: [out_channels, 3, kernel_h, kernel_w]
    out_channels, in_channels, kernel_h, kernel_w = old_weight.shape

    if verbose:
        print(f"\n=== Adapting Input Layer: 3 → 13 Channels ===")
        print(f"First conv layer: {first_conv_name}")
        print(f"Original weight shape: {old_weight.shape}")
        print(f"Kernel size: {kernel_h}x{kernel_w}")
        print(f"Out channels: {out_channels}")

    # Step 1: Average across RGB channels
    # [out_channels, 3, kernel_h, kernel_w] → [out_channels, 1, kernel_h, kernel_w]
    averaged_weight = old_weight.mean(dim=1, keepdim=True)

    if verbose:
        print(f"Averaged RGB weights shape: {averaged_weight.shape}")

    # Step 2: Replicate averaged weights to 13 channels
    # [out_channels, 1, kernel_h, kernel_w] → [out_channels, 13, kernel_h, kernel_w]
    new_weight = averaged_weight.repeat(1, 13, 1, 1)

    if verbose:
        print(f"New weight shape (13 channels): {new_weight.shape}")

    # Step 3: Create new conv layer with 13 input channels
    new_conv = nn.Conv2d(
        in_channels=13,
        out_channels=out_channels,
        kernel_size=(kernel_h, kernel_w),
        stride=first_conv.stride,
        padding=first_conv.padding,
        dilation=first_conv.dilation,
        groups=first_conv.groups,
        bias=first_conv.bias is not None,
    )

    # Copy weights and bias
    new_conv.weight.data = new_weight
    if first_conv.bias is not None:
        new_conv.bias.data = first_conv.bias.data.clone()

    # Replace the first conv layer in the model
    # Navigate through nested modules to replace
    if '.' in first_conv_name:
        parts = first_conv_name.split('.')
        parent = model
        for part in parts[:-1]:
            parent = getattr(parent, part)
        setattr(parent, parts[-1], new_conv)
    else:
        setattr(model, first_conv_name, new_conv)

    if verbose:
        print(f"✓ First conv layer replaced successfully")
        print(f"  New in_channels: {new_conv.in_channels}")

    return model


def replace_classification_head(model: nn.Module, num_classes: int = 10, verbose: bool = True) -> nn.Module:
    """
    Replace final classification head for EuroSAT (10 classes).

    Args:
        model: ConvNeXt model from timm
        num_classes: Number of output classes (default: 10 for EuroSAT)
        verbose: Print replacement details

    Returns:
        Modified model with new classification head
    """
    # In timm ConvNeXt models, the classifier is typically named 'head.fc' or 'head'
    if hasattr(model, 'head'):
        old_head = model.head
        if hasattr(old_head, 'fc'):
            # Case: model.head.fc
            old_fc = old_head.fc
            in_features = old_fc.in_features
            new_fc = nn.Linear(in_features, num_classes)

            # Initialize with small random weights (Xavier initialization)
            nn.init.xavier_uniform_(new_fc.weight)
            nn.init.zeros_(new_fc.bias)

            old_head.fc = new_fc

            if verbose:
                print(f"\n=== Replacing Classification Head ===")
                print(f"Old head shape: {old_fc.in_features} → {old_fc.out_features}")
                print(f"New head shape: {in_features} → {num_classes}")
                print(f"✓ Classification head replaced (model.head.fc)")

        elif isinstance(old_head, nn.Linear):
            # Case: model.head is directly a Linear layer
            in_features = old_head.in_features
            new_head = nn.Linear(in_features, num_classes)

            # Initialize with small random weights
            nn.init.xavier_uniform_(new_head.weight)
            nn.init.zeros_(new_head.bias)

            model.head = new_head

            if verbose:
                print(f"\n=== Replacing Classification Head ===")
                print(f"Old head shape: {old_head.in_features} → {old_head.out_features}")
                print(f"New head shape: {in_features} → {num_classes}")
                print(f"✓ Classification head replaced (model.head)")
    else:
        raise ValueError("Could not find classification head (model.head)")

    return model


def create_convnext_eurosat(
    pretrained: bool = True,
    num_classes: int = 10,
    freeze_backbone: bool = False,
    verbose: bool = True,
) -> nn.Module:
    """
    Create ConvNeXt-Tiny model adapted for EuroSAT 13-channel imagery.

    Args:
        pretrained: Load ImageNet-1K pretrained weights
        num_classes: Number of output classes (default: 10 for EuroSAT)
        freeze_backbone: If True, freeze all layers except classification head
        verbose: Print model adaptation details

    Returns:
        Adapted ConvNeXt model ready for EuroSAT training

    Example:
        >>> # Standard pretrained model for transfer learning
        >>> model = create_convnext_eurosat(pretrained=True, freeze_backbone=False)
        >>>
        >>> # Train only classification head (frozen backbone)
        >>> model = create_convnext_eurosat(pretrained=True, freeze_backbone=True)
        >>>
        >>> # Train from scratch (no pretrained weights)
        >>> model = create_convnext_eurosat(pretrained=False)
    """
    if verbose:
        print(f"\n{'='*60}")
        print(f"Creating ConvNeXt-Tiny for EuroSAT")
        print(f"{'='*60}")
        print(f"Pretrained: {pretrained}")
        print(f"Num classes: {num_classes}")
        print(f"Freeze backbone: {freeze_backbone}")

    # Step 1: Load ConvNeXt-Tiny from timm
    model = timm.create_model('convnext_tiny', pretrained=pretrained)

    if verbose:
        if pretrained:
            print(f"✓ Loaded ConvNeXt-Tiny with ImageNet-1K pretrained weights")
        else:
            print(f"✓ Initialized ConvNeXt-Tiny with random weights")

    # Step 2: Adapt input layer for 13 channels
    model = adapt_input_layer_to_13_channels(model, verbose=verbose)

    # Step 3: Replace classification head for EuroSAT
    model = replace_classification_head(model, num_classes=num_classes, verbose=verbose)

    # Step 4: Optionally freeze backbone for ablation study
    if freeze_backbone:
        if verbose:
            print(f"\n=== Freezing Backbone ===")

        # Freeze all parameters
        for param in model.parameters():
            param.requires_grad = False

        # Unfreeze classification head
        if hasattr(model, 'head'):
            if hasattr(model.head, 'fc'):
                for param in model.head.fc.parameters():
                    param.requires_grad = True
                if verbose:
                    print(f"✓ Frozen all layers except model.head.fc")
            elif isinstance(model.head, nn.Linear):
                for param in model.head.parameters():
                    param.requires_grad = True
                if verbose:
                    print(f"✓ Frozen all layers except model.head")

    # Print parameter counts
    if verbose:
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        frozen_params = total_params - trainable_params

        print(f"\n=== Parameter Summary ===")
        print(f"Total parameters: {total_params:,}")
        print(f"Trainable parameters: {trainable_params:,}")
        print(f"Frozen parameters: {frozen_params:,}")
        print(f"{'='*60}\n")

    return model


def verify_model_forward_pass(model: nn.Module, device: str = "cpu") -> None:
    """
    Verify that the adapted model can perform a forward pass with 13-channel input.

    Args:
        model: Adapted ConvNeXt model
        device: Device to run test on ('cpu' or 'cuda')
    """
    model = model.to(device)
    model.eval()

    # Create dummy 13-channel input: [batch_size, channels, height, width]
    dummy_input = torch.randn(2, 13, 224, 224).to(device)

    print(f"\n=== Verifying Forward Pass ===")
    print(f"Input shape: {dummy_input.shape}")
    print(f"Device: {device}")

    try:
        with torch.no_grad():
            output = model(dummy_input)

        print(f"Output shape: {output.shape}")
        print(f"✓ Forward pass successful!")

        # Check output shape
        expected_shape = (2, 10)  # [batch_size, num_classes]
        if output.shape == expected_shape:
            print(f"✓ Output shape matches expected: {expected_shape}")
        else:
            print(f"⚠ Warning: Output shape {output.shape} != expected {expected_shape}")

    except Exception as e:
        print(f"✗ Forward pass failed: {e}")
        raise


if __name__ == "__main__":
    """Quick test of model creation and forward pass."""
    print("Testing ConvNeXt EuroSAT Adaptation")
    print("=" * 60)

    # Test 1: Pretrained model
    print("\n### Test 1: Pretrained Model ###")
    model = create_convnext_eurosat(pretrained=True, freeze_backbone=False)
    verify_model_forward_pass(model, device="cpu")

    # Test 2: Frozen backbone
    print("\n### Test 2: Frozen Backbone ###")
    model_frozen = create_convnext_eurosat(pretrained=True, freeze_backbone=True)

    # Test 3: Random initialization
    print("\n### Test 3: Random Initialization (No Pretrained Weights) ###")
    model_scratch = create_convnext_eurosat(pretrained=False, freeze_backbone=False)

    print("\n" + "=" * 60)
    print("All tests completed successfully!")
