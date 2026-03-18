#!/usr/bin/env python3
"""
EuroSAT preprocessing pipeline.

What this script does:
1) Computes per-channel mean/std (13 channels) using TRAIN split only.
2) Resizes TIFF images from 64x64 to 224x224.
3) Caches resized arrays to disk as .npy files.
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

try:
    import tifffile
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "Missing dependency 'tifffile'. Install it with: pip install tifffile"
    ) from exc

try:
    from PIL import Image
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "Missing dependency 'Pillow'. Install it with: pip install Pillow"
    ) from exc


@dataclass(frozen=True)
class SampleRecord:
    filename: str
    label: int
    class_name: str


def read_split(csv_path: Path) -> list[SampleRecord]:
    records: list[SampleRecord] = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        required_cols = {"Filename", "Label", "ClassName"}
        if reader.fieldnames is None or not required_cols.issubset(set(reader.fieldnames)):
            raise ValueError(
                f"{csv_path} must contain columns {sorted(required_cols)}. "
                f"Found: {reader.fieldnames}"
            )
        for row in reader:
            records.append(
                SampleRecord(
                    filename=row["Filename"],
                    label=int(row["Label"]),
                    class_name=row["ClassName"],
                )
            )
    return records


def ensure_hwc(arr: np.ndarray) -> np.ndarray:
    """
    Ensure array shape is HxWxC for downstream resizing/stat computation.
    """
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D TIFF (H,W,C or C,H,W), got shape={arr.shape}")

    # Typical EuroSAT TIFF is HxWx13. If array is 13x64x64, convert to HxWxC.
    if arr.shape[0] == 13 and arr.shape[-1] != 13:
        arr = np.transpose(arr, (1, 2, 0))
    elif arr.shape[-1] != 13:
        raise ValueError(f"Expected 13 channels, got shape={arr.shape}")

    return arr


def resize_multichannel_hwc(image_hwc: np.ndarray, size: int) -> np.ndarray:
    """
    Resize HxWxC float image channel-wise with bilinear interpolation.
    Returns float32 HxWxC.
    """
    h, w, c = image_hwc.shape
    if h == size and w == size:
        return image_hwc.astype(np.float32, copy=False)

    resized = np.empty((size, size, c), dtype=np.float32)
    for ch in range(c):
        channel = image_hwc[:, :, ch].astype(np.float32, copy=False)
        pil_img = Image.fromarray(channel, mode="F")
        pil_resized = pil_img.resize((size, size), resample=Image.BILINEAR)
        resized[:, :, ch] = np.asarray(pil_resized, dtype=np.float32)
    return resized


def iter_unique_filenames(split_paths: Iterable[Path]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for split_path in split_paths:
        for rec in read_split(split_path):
            if rec.filename not in seen:
                seen.add(rec.filename)
                ordered.append(rec.filename)
    return ordered


def compute_train_stats(train_csv: Path, raw_root: Path) -> dict[str, object]:
    """
    Compute per-channel mean/std from train split only.
    Uses population statistics across all train pixels.
    """
    records = read_split(train_csv)
    channel_sum = np.zeros(13, dtype=np.float64)
    channel_sq_sum = np.zeros(13, dtype=np.float64)
    total_pixels = 0
    missing_files: list[str] = []

    for rec in records:
        tif_path = raw_root / rec.filename
        if not tif_path.exists():
            missing_files.append(rec.filename)
            continue

        arr = tifffile.imread(tif_path)
        arr = ensure_hwc(np.asarray(arr)).astype(np.float32, copy=False)
        flat = arr.reshape(-1, 13).astype(np.float64, copy=False)
        channel_sum += flat.sum(axis=0)
        channel_sq_sum += np.square(flat).sum(axis=0)
        total_pixels += flat.shape[0]

    if total_pixels == 0:
        raise RuntimeError(
            "No training pixels were processed. Check train.csv/raw paths and file existence."
        )

    mean = channel_sum / total_pixels
    var = (channel_sq_sum / total_pixels) - np.square(mean)
    # Numerical safety
    std = np.sqrt(np.clip(var, a_min=0.0, a_max=None))

    return {
        "train_images_total": len(records),
        "train_images_found": len(records) - len(missing_files),
        "train_images_missing": len(missing_files),
        "total_pixels": int(total_pixels),
        "mean": mean.tolist(),
        "std": std.tolist(),
        "missing_examples": missing_files[:50],
    }


def cache_resized_images(
    split_paths: Iterable[Path],
    raw_root: Path,
    processed_root: Path,
    target_size: int,
) -> dict[str, int]:
    processed = 0
    skipped_missing = 0
    skipped_existing = 0

    for rel_path in iter_unique_filenames(split_paths):
        src_path = raw_root / rel_path
        dst_path = (processed_root / rel_path).with_suffix(".npy")

        if dst_path.exists():
            skipped_existing += 1
            continue

        if not src_path.exists():
            skipped_missing += 1
            continue

        dst_path.parent.mkdir(parents=True, exist_ok=True)

        arr = tifffile.imread(src_path)
        arr = ensure_hwc(np.asarray(arr))
        resized = resize_multichannel_hwc(arr, size=target_size)

        # Save as HxWxC float32. Training code can transpose to CxHxW if needed.
        np.save(dst_path, resized.astype(np.float32, copy=False))
        processed += 1

    return {
        "cached_new": processed,
        "skipped_existing": skipped_existing,
        "skipped_missing": skipped_missing,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute train stats + cache resized TIFF arrays.")
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--splits-dir", type=Path, default=Path("data/splits"))
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed/cache_224"))
    parser.add_argument("--target-size", type=int, default=224)
    parser.add_argument(
        "--stats-out",
        type=Path,
        default=Path("data/processed/normalization_stats_train.json"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_csv = args.splits_dir / "train.csv"
    val_csv = args.splits_dir / "validation.csv"
    test_csv = args.splits_dir / "test.csv"

    for p in (train_csv, val_csv, test_csv):
        if not p.exists():
            raise FileNotFoundError(f"Missing split file: {p}")
    if not args.raw_dir.exists():
        raise FileNotFoundError(f"Missing raw data folder: {args.raw_dir}")

    print("Computing per-channel normalization stats from train split...")
    stats = compute_train_stats(train_csv=train_csv, raw_root=args.raw_dir)

    args.stats_out.parent.mkdir(parents=True, exist_ok=True)
    with args.stats_out.open("w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print(f"Saved stats to: {args.stats_out}")
    print(f"mean (13): {np.array(stats['mean']).round(6).tolist()}")
    print(f"std  (13): {np.array(stats['std']).round(6).tolist()}")

    print("\nResizing/caching images for train/validation/test splits...")
    cache_stats = cache_resized_images(
        split_paths=[train_csv, val_csv, test_csv],
        raw_root=args.raw_dir,
        processed_root=args.processed_dir,
        target_size=args.target_size,
    )
    print("Cache summary:")
    print(f"  cached_new      : {cache_stats['cached_new']}")
    print(f"  skipped_existing: {cache_stats['skipped_existing']}")
    print(f"  skipped_missing : {cache_stats['skipped_missing']}")
    print(f"Processed cache root: {args.processed_dir}")


if __name__ == "__main__":
    main()
