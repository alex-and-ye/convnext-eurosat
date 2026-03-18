#!/usr/bin/env python3
"""
ConvNeXt-Tiny setup for EuroSAT 13-band classification.

Implements:
1) Load ImageNet-1K pretrained ConvNeXt-Tiny
2) Inspect original in/out config
3) Replace first convolution to accept 13 channels
4) Initialize 13-channel stem from pretrained RGB weights
5) Replace classification head to 10 classes
6) Verify input/output tensor shapes with a dummy forward pass
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Iterable

import torch
import torch.nn as nn

try:
    import timm
except ImportError as exc:  # pragma: no cover
    raise ImportError("Missing dependency 'timm'. Install with: pip install timm") from exc

try:
    import tifffile
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "Missing dependency 'tifffile'. Install with: pip install tifffile"
    ) from exc


DEFAULT_S2_BAND_ORDER = [
    "B01",
    "B02",
    "B03",
    "B04",
    "B05",
    "B06",
    "B07",
    "B08",
    "B8A",
    "B09",
    "B10",
    "B11",
    "B12",
]


def _parse_band_tokens(text: str) -> list[str]:
    """
    Extract Sentinel-2-like band names from metadata text.
    Example matches: B01, B02, B8A, B10, B12.
    """
    tokens = re.findall(r"\bB(?:0[1-9]|1[0-2]|8A)\b", text.upper())
    unique: list[str] = []
    seen: set[str] = set()
    for token in tokens:
        if token not in seen:
            seen.add(token)
            unique.append(token)
    return unique


def detect_band_order_from_tif(sample_tif: Path) -> list[str]:
    """
    Try to detect band order from TIFF metadata.
    Falls back to common Sentinel-2 order when metadata is insufficient.
    """
    tf = tifffile.TiffFile(str(sample_tif))
    try:
        tags = tf.pages[0].tags
        candidates: list[str] = []

        for key in ("ImageDescription", "DocumentName", "Software"):
            if key in tags:
                value = str(tags[key].value)
                candidates.extend(_parse_band_tokens(value))

                # Some tools store JSON in ImageDescription.
                try:
                    maybe_json = json.loads(value)
                except Exception:
                    maybe_json = None
                if isinstance(maybe_json, dict):
                    candidates.extend(_parse_band_tokens(json.dumps(maybe_json)))

        # If we captured exactly 13 unique bands, treat as source of truth.
        unique: list[str] = []
        seen: set[str] = set()
        for band in candidates:
            if band not in seen:
                seen.add(band)
                unique.append(band)
        if len(unique) == 13:
            return unique
    finally:
        tf.close()

    return DEFAULT_S2_BAND_ORDER.copy()


def find_first_conv2d(model: nn.Module) -> tuple[str, nn.Conv2d]:
    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d):
            return name, module
    raise RuntimeError("No Conv2d module found in model.")


def get_parent_module(root: nn.Module, module_path: str) -> tuple[nn.Module, str]:
    """
    Return (parent_module, child_name) for a dotted module path.
    """
    parts = module_path.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    return parent, parts[-1]


def replace_first_conv_with_13ch(
    model: nn.Module,
    rgb_target_indices: Iterable[int],
    in_chans: int = 13,
) -> tuple[str, nn.Conv2d, nn.Conv2d]:
    conv_name, old_conv = find_first_conv2d(model)

    if old_conv.in_channels != 3:
        raise ValueError(
            f"Expected pretrained first conv to have 3 input channels, got {old_conv.in_channels}."
        )
    if in_chans < 3:
        raise ValueError("in_chans must be >= 3.")

    rgb_target_indices = tuple(rgb_target_indices)
    if len(rgb_target_indices) != 3:
        raise ValueError("rgb_target_indices must have 3 indices for R,G,B.")
    if any(i < 0 or i >= in_chans for i in rgb_target_indices):
        raise ValueError(f"rgb_target_indices must be in [0, {in_chans - 1}]")
    if len(set(rgb_target_indices)) != 3:
        raise ValueError("rgb_target_indices must be unique indices.")

    new_conv = nn.Conv2d(
        in_channels=in_chans,
        out_channels=old_conv.out_channels,
        kernel_size=old_conv.kernel_size,
        stride=old_conv.stride,
        padding=old_conv.padding,
        dilation=old_conv.dilation,
        groups=old_conv.groups,
        bias=(old_conv.bias is not None),
        padding_mode=old_conv.padding_mode,
    )

    with torch.no_grad():
        # Base fill for all channels: mean of pretrained RGB filters.
        # old_conv.weight: [out_c, 3, k, k]
        rgb_mean = old_conv.weight.mean(dim=1, keepdim=True)  # [out_c, 1, k, k]
        new_conv.weight.copy_(rgb_mean.repeat(1, in_chans, 1, 1))

        # Copy pretrained RGB into exact Sentinel-2 slots (R,G,B respectively).
        # old channel 0=R, 1=G, 2=B for ImageNet pretrained models.
        r_idx, g_idx, b_idx = rgb_target_indices
        new_conv.weight[:, r_idx, :, :].copy_(old_conv.weight[:, 0, :, :])
        new_conv.weight[:, g_idx, :, :].copy_(old_conv.weight[:, 1, :, :])
        new_conv.weight[:, b_idx, :, :].copy_(old_conv.weight[:, 2, :, :])

        if old_conv.bias is not None and new_conv.bias is not None:
            new_conv.bias.copy_(old_conv.bias)

    parent, child_name = get_parent_module(model, conv_name)
    setattr(parent, child_name, new_conv)
    return conv_name, old_conv, new_conv


def setup_convnext_tiny_eurosat(
    num_classes: int = 10,
    in_chans: int = 13,
    band_order: list[str] | None = None,
    rgb_bands: tuple[str, str, str] = ("B04", "B03", "B02"),  # (R,G,B)
    pretrained: bool = True,
    device: str = "cpu",
) -> tuple[nn.Module, dict[str, object]]:
    model = timm.create_model("convnext_tiny", pretrained=pretrained)

    # Step 2: inspect original expected input/output dimensions.
    conv_name, first_conv = find_first_conv2d(model)
    original_in_channels = first_conv.in_channels
    original_num_classes = (
        int(model.num_classes) if hasattr(model, "num_classes") else 1000
    )

    if band_order is None:
        band_order = DEFAULT_S2_BAND_ORDER.copy()
    if len(band_order) != in_chans:
        raise ValueError(
            f"band_order length ({len(band_order)}) must match in_chans ({in_chans})."
        )

    band_to_idx = {band.upper(): idx for idx, band in enumerate(band_order)}
    try:
        rgb_target_indices = tuple(band_to_idx[b.upper()] for b in rgb_bands)
    except KeyError as exc:
        missing = str(exc).strip("'")
        raise ValueError(
            f"RGB band '{missing}' not present in band_order={band_order}"
        ) from exc

    # Step 3 + 4: replace stem conv and initialize from pretrained RGB filters.
    conv_name, _old_conv, new_conv = replace_first_conv_with_13ch(
        model=model,
        rgb_target_indices=rgb_target_indices,
        in_chans=in_chans,
    )

    # Step 5: replace classifier head for EuroSAT (10 classes).
    if hasattr(model, "reset_classifier"):
        model.reset_classifier(num_classes=num_classes)
    else:
        # Fallback for models without timm-style reset_classifier.
        if hasattr(model, "head") and hasattr(model.head, "fc"):
            in_features = model.head.fc.in_features
            model.head.fc = nn.Linear(in_features, num_classes)
        else:
            raise RuntimeError("Could not locate classifier head to replace.")

    model = model.to(device)

    # Step 6: sanity check output shape with dummy 13-channel input.
    model.eval()
    with torch.no_grad():
        x = torch.randn(2, in_chans, 224, 224, device=device)
        y = model(x)
    if tuple(y.shape) != (2, num_classes):
        raise RuntimeError(
            f"Sanity check failed: expected output (2, {num_classes}), got {tuple(y.shape)}"
        )

    summary: dict[str, object] = {
        "model_name": "convnext_tiny",
        "pretrained": pretrained,
        "original_input_channels": original_in_channels,
        "original_num_classes": original_num_classes,
        "new_input_channels": new_conv.in_channels,
        "new_num_classes": num_classes,
        "first_conv_path": conv_name,
        "first_conv_kernel_size": tuple(new_conv.kernel_size),
        "first_conv_stride": tuple(new_conv.stride),
        "first_conv_padding": tuple(new_conv.padding),
        "band_order": band_order,
        "rgb_bands": list(rgb_bands),
        "rgb_target_indices": list(rgb_target_indices),
        "sanity_input_shape": [2, in_chans, 224, 224],
        "sanity_output_shape": list(y.shape),
    }
    return model, summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Set up ConvNeXt-Tiny for EuroSAT 13-band input.")
    parser.add_argument("--num-classes", type=int, default=10)
    parser.add_argument("--in-chans", type=int, default=13)
    parser.add_argument(
        "--rgb-bands",
        type=str,
        default="B04,B03,B02",
        help="Comma-separated band names used for R,G,B in your TIFF order.",
    )
    parser.add_argument(
        "--band-order",
        type=str,
        default=",".join(DEFAULT_S2_BAND_ORDER),
        help="Comma-separated order of channels in TIFF files (length must equal in_chans).",
    )
    parser.add_argument(
        "--sample-tif",
        type=Path,
        default=None,
        help="Optional sample TIFF for metadata-based band-order detection.",
    )
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument(
        "--summary-out",
        type=Path,
        default=Path("outputs/model_setup/convnext_tiny_eurosat_summary.json"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    rgb_bands = tuple(token.strip().upper() for token in args.rgb_bands.split(","))
    if len(rgb_bands) != 3:
        raise ValueError("--rgb-bands must contain exactly 3 bands for R,G,B.")

    if args.sample_tif is not None:
        if not args.sample_tif.exists():
            raise FileNotFoundError(f"sample_tif not found: {args.sample_tif}")
        detected_order = detect_band_order_from_tif(args.sample_tif)
        band_order = detected_order
        print(f"Band order inferred/fallback from sample TIFF: {band_order}")
    else:
        band_order = [token.strip().upper() for token in args.band_order.split(",")]

    model, summary = setup_convnext_tiny_eurosat(
        num_classes=args.num_classes,
        in_chans=args.in_chans,
        band_order=band_order,
        rgb_bands=rgb_bands,  # (R,G,B)
        pretrained=not args.no_pretrained,
        device=args.device,
    )

    print("Model setup complete:")
    print(json.dumps(summary, indent=2))

    # Persist setup report for reproducibility.
    args.summary_out.parent.mkdir(parents=True, exist_ok=True)
    with args.summary_out.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved model setup summary to: {args.summary_out}")

    # Keep reference alive so users can import this script and reuse setup function.
    _ = model


if __name__ == "__main__":
    main()
