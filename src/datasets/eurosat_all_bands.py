from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

try:
    import tifffile
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "Missing dependency 'tifffile'. Install with: pip install tifffile"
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


def ensure_hwc(arr: np.ndarray, expected_channels: int = 13) -> np.ndarray:
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D array, got shape={arr.shape}")

    if arr.shape[-1] == expected_channels:
        return arr

    if arr.shape[0] == expected_channels:
        return np.transpose(arr, (1, 2, 0))

    raise ValueError(
        f"Could not interpret array as HWC with {expected_channels} channels. shape={arr.shape}"
    )


def resize_multichannel_hwc(image_hwc: np.ndarray, size: int) -> np.ndarray:
    h, w, c = image_hwc.shape
    if h == size and w == size:
        return image_hwc.astype(np.float32, copy=False)

    out = np.empty((size, size, c), dtype=np.float32)
    for ch in range(c):
        channel = image_hwc[:, :, ch].astype(np.float32, copy=False)
        pil = Image.fromarray(channel, mode="F")
        pil = pil.resize((size, size), resample=Image.BILINEAR)
        out[:, :, ch] = np.asarray(pil, dtype=np.float32)
    return out


class EuroSATAllBandsDataset(Dataset[tuple[torch.Tensor, int]]):
    """
    Loads EuroSAT all-band samples from split CSV.

    Prefers cached `.npy` arrays in processed_dir; falls back to raw TIFF.
    Expected array shape on disk: HWC with 13 channels.
    Returns tensor shape: CHW float32 and int class label.
    """

    def __init__(
        self,
        split_csv: Path,
        raw_dir: Path,
        processed_dir: Path,
        mean: list[float],
        std: list[float],
        expected_channels: int = 13,
        image_size: int = 224,
    ) -> None:
        self.records = read_split(split_csv)
        self.raw_dir = raw_dir
        self.processed_dir = processed_dir
        self.expected_channels = expected_channels
        self.image_size = image_size
        self.mean = torch.tensor(mean, dtype=torch.float32).view(-1, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32).view(-1, 1, 1)

        if self.mean.numel() != expected_channels or self.std.numel() != expected_channels:
            raise ValueError(
                f"Normalization stats must have {expected_channels} values. "
                f"Got mean={self.mean.numel()}, std={self.std.numel()}."
            )

    def __len__(self) -> int:
        return len(self.records)

    def _load_hwc(self, rel_path: str) -> np.ndarray:
        npy_path = (self.processed_dir / rel_path).with_suffix(".npy")
        if npy_path.exists():
            arr = np.load(npy_path)
            arr = ensure_hwc(np.asarray(arr), expected_channels=self.expected_channels)
            return arr.astype(np.float32, copy=False)

        tif_path = self.raw_dir / rel_path
        if not tif_path.exists():
            raise FileNotFoundError(
                f"Missing both cache and raw file for sample: {rel_path}. "
                f"Checked {npy_path} and {tif_path}."
            )
        arr = tifffile.imread(tif_path)
        arr = ensure_hwc(np.asarray(arr), expected_channels=self.expected_channels)
        arr = resize_multichannel_hwc(arr, size=self.image_size)
        return arr.astype(np.float32, copy=False)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        rec = self.records[idx]
        arr_hwc = self._load_hwc(rec.filename)
        x = torch.from_numpy(arr_hwc).permute(2, 0, 1).contiguous().float()

        # Channel-wise normalization from train split stats.
        x = (x - self.mean) / torch.clamp(self.std, min=1e-6)
        y = int(rec.label)
        return x, y
