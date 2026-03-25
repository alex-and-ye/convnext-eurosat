#!/usr/bin/env python3
"""
Script to run all ablation studies for the project.

This script automates running:
- Ablation A1.1: ImageNet pretrained (baseline)
- Ablation A1.2: Train from scratch (no pretrained weights)
- Ablation A1.3: Frozen backbone (only train classifier head)
- Ablation A2.1: No augmentation
- Ablation A2.2: Standard augmentation (flips only)
- Ablation A2.3: Satellite augmentation (flips + 90-degree rotation)

Usage:
    python scripts/run_ablations.py --ablation all
    python scripts/run_ablations.py --ablation a1.1 a1.2 a1.3
    python scripts/run_ablations.py --ablation a2.1 a2.2 a2.3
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

ALL_ABLATIONS = ["a1.1", "a1.2", "a1.3", "a2.1", "a2.2", "a2.3"]
ABLATION_FAMILIES = {
    "a1.1": "a1",
    "a1.2": "a1",
    "a1.3": "a1",
    "a2.1": "a2",
    "a2.2": "a2",
    "a2.3": "a2",
}
EXPERIMENT_PREFIXES = {
    "a1.1": "baseline",
    "a1.2": "ablation_a1.2_scratch",
    "a1.3": "ablation_a1.3_frozen",
    "a2.1": "ablation_a2.1_no_aug",
    "a2.2": "ablation_a2.2_standard_aug",
    "a2.3": "ablation_a2.3_satellite_aug",
}


def run_command(command: list[str], description: str):
    """Run a shell command and handle errors."""
    print(f"\n{'='*60}")
    print(f"{description}")
    print(f"{'='*60}")
    print(f"Command: {' '.join(command)}\n")

    try:
        result = subprocess.run(command, check=True, text=True)
        print(f"[OK] {description} completed successfully\n")
        return True
    except subprocess.CalledProcessError as e:
        print(f"[ERROR] {description} failed with error: {e}\n")
        return False


def build_train_command(
    args,
    experiment: str,
    description: str,
    augmentation: str | None = None,
    experiment_name: str | None = None,
):
    """Build and run a training command for one ablation."""
    command = [
        sys.executable, "scripts/train.py",
        "--experiment", experiment,
        "--epochs", str(args.epochs),
        "--batch-size", str(args.batch_size),
        "--device", args.device,
    ]

    if augmentation is not None:
        command.extend(["--augmentation", augmentation])
    if experiment_name is not None:
        command.extend(["--experiment-name", experiment_name])
    if args.num_workers is not None:
        command.extend(["--num-workers", str(args.num_workers)])
    if args.scheduler is not None:
        command.extend(["--scheduler", args.scheduler])
    if args.warmup_epochs is not None:
        command.extend(["--warmup-epochs", str(args.warmup_epochs)])

    return run_command(command, description)


def run_ablation_a1_1(args):
    """
    Ablation A1.1: ImageNet pretrained (baseline).
    """
    return build_train_command(
        args,
        experiment="baseline",
        description="Ablation A1.1: ImageNet Pretrained",
    )


def run_ablation_a1_2(args):
    """
    Ablation A1.2: Train from scratch (no pretrained weights).
    """
    return build_train_command(
        args,
        experiment="scratch",
        description="Ablation A1.2: Train from Scratch",
    )


def run_ablation_a1_3(args):
    """
    Ablation A1.3: Frozen backbone (only train classifier head).
    """
    return build_train_command(
        args,
        experiment="frozen",
        description="Ablation A1.3: Frozen Backbone",
    )


def run_ablation_a2_1(args):
    """
    Ablation A2.1: No augmentation on the baseline model.
    """
    return build_train_command(
        args,
        experiment="baseline",
        description="Ablation A2.1: No Augmentation",
        augmentation="none",
        experiment_name=EXPERIMENT_PREFIXES["a2.1"],
    )


def run_ablation_a2_2(args):
    """
    Ablation A2.2: Standard augmentation (flips only) on the baseline model.
    """
    return build_train_command(
        args,
        experiment="baseline",
        description="Ablation A2.2: Standard Augmentation",
        augmentation="standard",
        experiment_name=EXPERIMENT_PREFIXES["a2.2"],
    )


def run_ablation_a2_3(args):
    """
    Ablation A2.3: Satellite augmentation on the baseline model.
    """
    return build_train_command(
        args,
        experiment="baseline",
        description="Ablation A2.3: Satellite Augmentation",
        augmentation="satellite",
        experiment_name=EXPERIMENT_PREFIXES["a2.3"],
    )


def expand_ablation_selection(selected_ablations: list[str]) -> list[str]:
    """Expand convenience ablation selectors into explicit runs."""
    if "all" in selected_ablations:
        return ALL_ABLATIONS.copy()
    return selected_ablations


def get_comparison_metadata(selected_ablations: list[str]) -> tuple[str, str, set[str]]:
    """Return comparison filename stem, plot title, and experiment prefixes."""
    families = {ABLATION_FAMILIES[ablation] for ablation in selected_ablations}

    if families == {"a1"}:
        experiment_prefixes = {
            prefix
            for ablation, prefix in EXPERIMENT_PREFIXES.items()
            if ABLATION_FAMILIES[ablation] == "a1"
        }
        return "ablation_a1_comparison", "Ablation A1 Comparison", experiment_prefixes
    if families == {"a2"}:
        experiment_prefixes = {
            prefix
            for ablation, prefix in EXPERIMENT_PREFIXES.items()
            if ABLATION_FAMILIES[ablation] == "a2"
        }
        return "ablation_a2_comparison", "Ablation A2 Comparison", experiment_prefixes

    experiment_prefixes = {EXPERIMENT_PREFIXES[ablation] for ablation in selected_ablations}
    return "ablation_comparison", "Ablation Study Comparison", experiment_prefixes


def collect_results(output_dir: Path, experiment_prefixes: set[str] | None = None) -> list[dict]:
    """
    Collect results from all ablation experiments.

    Args:
        output_dir: Experiments output directory
        experiment_prefixes: Optional experiment name prefixes to filter results

    Returns:
        List of result dictionaries
    """
    results = []

    # Result files are saved directly inside each experiment run directory.
    result_files = list(output_dir.glob("*/*_results.json"))

    for result_file in result_files:
        try:
            with open(result_file, "r") as f:
                result = json.load(f)
                if experiment_prefixes is not None and not any(
                    result["experiment_name"].startswith(prefix)
                    for prefix in experiment_prefixes
                ):
                    continue
                results.append(result)
        except Exception as e:
            print(f"[WARN] Failed to load {result_file}: {e}")

    return results


def generate_comparison_report(output_dir: Path, selected_ablations: list[str]):
    """
    Generate comparison report for all ablation studies.

    Args:
        output_dir: Output directory for comparison report
        selected_ablations: Ablations to include in the comparison
    """
    print(f"\n{'='*60}")
    print("Generating Comparison Report")
    print(f"{'='*60}\n")

    comparison_name, comparison_title, experiment_prefixes = get_comparison_metadata(
        selected_ablations
    )

    # Collect results
    results = collect_results(output_dir, experiment_prefixes=experiment_prefixes)

    if len(results) == 0:
        print("[WARN] No results found. Make sure experiments have been run.")
        return

    # Create comparison
    comparison_dir = output_dir / "comparison"
    comparison_dir.mkdir(parents=True, exist_ok=True)

    # Generate comparison report
    compare_experiments(
        results_list=results,
        output_path=comparison_dir / f"{comparison_name}.json",
    )

    # Generate comparison plot
    plot_experiment_comparison(
        results_list=results,
        output_path=comparison_dir / f"{comparison_name}.png",
        title=comparison_title,
    )

    print(f"\nComparison report saved to: {comparison_dir}")


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Run ablation studies")

    # Which ablations to run
    parser.add_argument(
        "--ablation",
        nargs="+",
        choices=["a1.1", "a1.2", "a1.3", "a2.1", "a2.2", "a2.3", "all"],
        default=["all"],
        help="Which ablations to run",
    )

    # Training hyperparameters
    parser.add_argument("--epochs", type=int, default=30, help="Number of epochs")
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
    ablations_to_run = expand_ablation_selection(args.ablation)

    if not args.compare_only:
        success_count = 0
        total_count = len(ablations_to_run)

        for ablation in ablations_to_run:
            if ablation == "a1.1":
                success = run_ablation_a1_1(args)
            elif ablation == "a1.2":
                success = run_ablation_a1_2(args)
            elif ablation == "a1.3":
                success = run_ablation_a1_3(args)
            elif ablation == "a2.1":
                success = run_ablation_a2_1(args)
            elif ablation == "a2.2":
                success = run_ablation_a2_2(args)
            elif ablation == "a2.3":
                success = run_ablation_a2_3(args)
            else:
                print(f"[WARN] Unknown ablation: {ablation}")
                continue

            if success:
                success_count += 1

        print(f"\n{'='*60}")
        print(f"Ablation Studies Complete")
        print(f"Successful: {success_count}/{total_count}")
        print(f"{'='*60}\n")

    # Generate comparison report
    generate_comparison_report(output_dir, ablations_to_run)

    print(f"\n{'='*60}")
    print("All tasks complete!")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
