#!/usr/bin/env python3
"""
Script to run all ablation studies for the project.

This script automates running:
- Ablation A1.1: ImageNet pretrained (baseline)
- Ablation A1.2: Train from scratch (no pretrained weights)
- Ablation A1.3: Frozen backbone (only train classifier head)

Usage:
    python scripts/run_ablations.py --all
    python scripts/run_ablations.py --ablation a1.1 a1.2 a1.3
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.evaluation.metrics import compare_experiments
from src.visualization.plots import plot_experiment_comparison


def run_command(command: list[str], description: str):
    """Run a shell command and handle errors."""
    print(f"\n{'='*60}")
    print(f"{description}")
    print(f"{'='*60}")
    print(f"Command: {' '.join(command)}\n")

    try:
        result = subprocess.run(command, check=True, text=True)
        print(f"✓ {description} completed successfully\n")
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ {description} failed with error: {e}\n")
        return False


def run_ablation_a1_1(args):
    """
    Ablation A1.1: ImageNet pretrained (baseline).
    """
    command = [
        "python", "scripts/train.py",
        "--experiment", "baseline",
        "--epochs", str(args.epochs),
        "--batch-size", str(args.batch_size),
        "--device", args.device,
    ]

    if args.num_workers is not None:
        command.extend(["--num-workers", str(args.num_workers)])
    if args.scheduler is not None:
        command.extend(["--scheduler", args.scheduler])
    if args.warmup_epochs is not None:
        command.extend(["--warmup-epochs", str(args.warmup_epochs)])

    return run_command(command, "Ablation A1.1: ImageNet Pretrained")


def run_ablation_a1_2(args):
    """
    Ablation A1.2: Train from scratch (no pretrained weights).
    """
    command = [
        "python", "scripts/train.py",
        "--experiment", "scratch",
        "--epochs", str(args.epochs),
        "--batch-size", str(args.batch_size),
        "--device", args.device,
    ]

    if args.num_workers is not None:
        command.extend(["--num-workers", str(args.num_workers)])
    if args.scheduler is not None:
        command.extend(["--scheduler", args.scheduler])
    if args.warmup_epochs is not None:
        command.extend(["--warmup-epochs", str(args.warmup_epochs)])

    return run_command(command, "Ablation A1.2: Train from Scratch")


def run_ablation_a1_3(args):
    """
    Ablation A1.3: Frozen backbone (only train classifier head).
    """
    command = [
        "python", "scripts/train.py",
        "--experiment", "frozen",
        "--epochs", str(args.epochs),
        "--batch-size", str(args.batch_size),
        "--device", args.device,
    ]

    if args.num_workers is not None:
        command.extend(["--num-workers", str(args.num_workers)])
    if args.scheduler is not None:
        command.extend(["--scheduler", args.scheduler])
    if args.warmup_epochs is not None:
        command.extend(["--warmup-epochs", str(args.warmup_epochs)])

    return run_command(command, "Ablation A1.3: Frozen Backbone")


def collect_results(output_dir: Path) -> list[dict]:
    """
    Collect results from all ablation experiments.

    Args:
        output_dir: Experiments output directory

    Returns:
        List of result dictionaries
    """
    results = []

    # Find all result files
    result_files = list(output_dir.glob("*/baseline_*/*_results.json"))
    result_files.extend(list(output_dir.glob("*/ablation_*/*_results.json")))

    for result_file in result_files:
        try:
            with open(result_file, "r") as f:
                result = json.load(f)
                results.append(result)
        except Exception as e:
            print(f"⚠ Failed to load {result_file}: {e}")

    return results


def generate_comparison_report(output_dir: Path):
    """
    Generate comparison report for all ablation studies.

    Args:
        output_dir: Output directory for comparison report
    """
    print(f"\n{'='*60}")
    print("Generating Comparison Report")
    print(f"{'='*60}\n")

    # Collect results
    results = collect_results(Path("experiments"))

    if len(results) == 0:
        print("⚠ No results found. Make sure experiments have been run.")
        return

    # Create comparison
    comparison_dir = output_dir / "comparison"
    comparison_dir.mkdir(parents=True, exist_ok=True)

    # Generate comparison report
    compare_experiments(
        results_list=results,
        output_path=comparison_dir / "ablation_comparison.json",
    )

    # Generate comparison plot
    plot_experiment_comparison(
        results_list=results,
        output_path=comparison_dir / "ablation_comparison.png",
        title="Ablation Study Comparison",
    )

    print(f"\nComparison report saved to: {comparison_dir}")


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Run ablation studies")

    # Which ablations to run
    parser.add_argument(
        "--ablation",
        nargs="+",
        choices=["a1.1", "a1.2", "a1.3", "all"],
        default=["all"],
        help="Which ablations to run",
    )

    # Training hyperparameters
    parser.add_argument("--epochs", type=int, default=40, help="Number of epochs")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size")
    parser.add_argument("--device", type=str, default="cuda", help="Device (cuda or cpu)")
    parser.add_argument("--num-workers", type=int, help="Number of data loading workers")
    parser.add_argument(
        "--scheduler",
        type=str,
        choices=["cosine", "cosine_with_warmup", "step", "none"],
        help="Learning rate scheduler to pass through to scripts/train.py",
    )
    parser.add_argument(
        "--warmup-epochs",
        type=int,
        help="Warmup epochs to pass through to scripts/train.py",
    )

    # Output
    parser.add_argument(
        "--output-dir",
        type=str,
        default="experiments",
        help="Output directory",
    )

    # Skip training (only generate report)
    parser.add_argument(
        "--compare-only",
        action="store_true",
        help="Only generate comparison report (skip training)",
    )

    return parser.parse_args()


def main():
    """Main function."""
    args = parse_args()

    print(f"\n{'='*60}")
    print("ConvNeXt EuroSAT Ablation Studies")
    print(f"{'='*60}")
    print(f"Ablations to run: {args.ablation}")
    print(f"Epochs: {args.epochs}")
    print(f"Batch size: {args.batch_size}")
    print(f"Device: {args.device}")
    print(f"Output directory: {args.output_dir}")
    print(f"{'='*60}\n")

    output_dir = Path(args.output_dir)

    # Run ablations
    if not args.compare_only:
        ablations_to_run = args.ablation
        if "all" in ablations_to_run:
            ablations_to_run = ["a1.1", "a1.2", "a1.3"]

        success_count = 0
        total_count = len(ablations_to_run)

        for ablation in ablations_to_run:
            if ablation == "a1.1":
                success = run_ablation_a1_1(args)
            elif ablation == "a1.2":
                success = run_ablation_a1_2(args)
            elif ablation == "a1.3":
                success = run_ablation_a1_3(args)
            else:
                print(f"⚠ Unknown ablation: {ablation}")
                continue

            if success:
                success_count += 1

        print(f"\n{'='*60}")
        print(f"Ablation Studies Complete")
        print(f"Successful: {success_count}/{total_count}")
        print(f"{'='*60}\n")

    # Generate comparison report
    generate_comparison_report(output_dir)

    print(f"\n{'='*60}")
    print("All tasks complete!")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
