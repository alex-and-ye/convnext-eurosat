#!/usr/bin/env python3
"""
Verify that all files referenced in split CSVs exist under raw folder.

Outputs per-split and global stats to terminal.
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from dataclasses import dataclass
from pathlib import Path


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


def verify_split(split_name: str, csv_path: Path, raw_root: Path) -> dict[str, object]:
    records = read_split(csv_path)
    total = len(records)
    exists_count = 0
    missing: list[SampleRecord] = []
    class_counts: Counter[str] = Counter()
    class_missing_counts: Counter[str] = Counter()
    unique_files: set[str] = set()

    for rec in records:
        unique_files.add(rec.filename)
        class_counts[rec.class_name] += 1
        file_path = raw_root / rec.filename
        if file_path.exists():
            exists_count += 1
        else:
            missing.append(rec)
            class_missing_counts[rec.class_name] += 1

    duplicate_entries = total - len(unique_files)

    return {
        "split_name": split_name,
        "total_rows": total,
        "unique_files": len(unique_files),
        "duplicate_rows": duplicate_entries,
        "exists": exists_count,
        "missing": len(missing),
        "class_counts": class_counts,
        "class_missing_counts": class_missing_counts,
        "missing_examples": missing[:20],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify split CSV file paths against raw folder.")
    parser.add_argument("--splits-dir", type=Path, default=Path("data/splits"))
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    return parser.parse_args()


def print_split_report(report: dict[str, object]) -> None:
    split_name = report["split_name"]
    total_rows = report["total_rows"]
    unique_files = report["unique_files"]
    duplicate_rows = report["duplicate_rows"]
    exists_count = report["exists"]
    missing_count = report["missing"]
    class_counts: Counter[str] = report["class_counts"]  # type: ignore[assignment]
    class_missing_counts: Counter[str] = report["class_missing_counts"]  # type: ignore[assignment]
    missing_examples: list[SampleRecord] = report["missing_examples"]  # type: ignore[assignment]

    print(f"\n[{split_name}]")
    print(f"  total_rows    : {total_rows}")
    print(f"  unique_files  : {unique_files}")
    print(f"  duplicate_rows: {duplicate_rows}")
    print(f"  exists        : {exists_count}")
    print(f"  missing       : {missing_count}")

    if class_counts:
        print("  class distribution:")
        for cls in sorted(class_counts):
            print(f"    - {cls}: {class_counts[cls]}")

    if missing_count:
        print("  missing by class:")
        for cls in sorted(class_missing_counts):
            print(f"    - {cls}: {class_missing_counts[cls]}")

        print("  missing examples:")
        for rec in missing_examples:
            print(f"    - {rec.filename} (label={rec.label}, class={rec.class_name})")


def main() -> None:
    args = parse_args()
    split_files = {
        "train": args.splits_dir / "train.csv",
        "validation": args.splits_dir / "validation.csv",
        "test": args.splits_dir / "test.csv",
    }

    if not args.raw_dir.exists():
        raise FileNotFoundError(f"Raw directory not found: {args.raw_dir}")
    for name, path in split_files.items():
        if not path.exists():
            raise FileNotFoundError(f"Split file missing for {name}: {path}")

    print(f"Raw dir: {args.raw_dir.resolve()}")
    print(f"Splits : {args.splits_dir.resolve()}")
    print("-" * 60)

    reports = [verify_split(name, path, args.raw_dir) for name, path in split_files.items()]
    for report in reports:
        print_split_report(report)

    # Global overlap/missing summary
    split_to_files: dict[str, set[str]] = {}
    all_missing = 0
    for report in reports:
        name = str(report["split_name"])
        records = read_split(split_files[name])
        split_to_files[name] = {r.filename for r in records}
        all_missing += int(report["missing"])

    train_files = split_to_files["train"]
    val_files = split_to_files["validation"]
    test_files = split_to_files["test"]

    overlap_train_val = len(train_files & val_files)
    overlap_train_test = len(train_files & test_files)
    overlap_val_test = len(val_files & test_files)

    union_total = len(train_files | val_files | test_files)
    print("\n[global]")
    print(f"  unique_files_across_splits: {union_total}")
    print(f"  total_missing_rows        : {all_missing}")
    print(f"  overlap(train, validation): {overlap_train_val}")
    print(f"  overlap(train, test)      : {overlap_train_test}")
    print(f"  overlap(validation, test) : {overlap_val_test}")

    if all_missing == 0:
        print("\nResult: OK - all split-referenced files exist in raw folder.")
    else:
        print("\nResult: FAIL - one or more split-referenced files are missing.")


if __name__ == "__main__":
    main()
