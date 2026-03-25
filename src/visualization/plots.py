"""
Visualization utilities for EuroSAT experiments.

Includes:
- Confusion matrix plots
- Training curve plots (loss, accuracy)
- Per-class accuracy bar charts
- Experiment comparison plots
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


def plot_confusion_matrix(
    confusion_matrix: np.ndarray,
    class_names: list[str],
    output_path: Path | str,
    normalize: bool = False,
    title: str = "Confusion Matrix",
    figsize: tuple = (12, 10),
    cmap: str = "Blues",
):
    """
    Plot confusion matrix as a heatmap.

    Args:
        confusion_matrix: Confusion matrix (N x N numpy array)
        class_names: List of class names
        output_path: Path to save the plot
        normalize: If True, normalize by row (true labels)
        title: Plot title
        figsize: Figure size
        cmap: Colormap
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Normalize if requested
    cm = confusion_matrix.copy()
    if normalize:
        cm = cm.astype("float") / cm.sum(axis=1, keepdims=True)
        fmt = ".2f"
    else:
        fmt = "d"

    # Create figure
    fig, ax = plt.subplots(figsize=figsize)

    # Plot heatmap
    sns.heatmap(
        cm,
        annot=True,
        fmt=fmt,
        cmap=cmap,
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
        cbar_kws={"label": "Normalized Count" if normalize else "Count"},
    )

    # Labels and title
    ax.set_xlabel("Predicted Label", fontsize=12)
    ax.set_ylabel("True Label", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")

    # Rotate x-axis labels
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved confusion matrix plot: {output_path}")


def plot_training_curves(
    history: dict,
    output_path: Path | str,
    metrics: list[str] = ["loss", "acc"],
    figsize: tuple = (14, 5),
):
    """
    Plot training curves (loss and accuracy).

    Args:
        history: Training history dictionary containing:
            - train_loss, train_acc, val_loss, val_acc
        output_path: Path to save the plot
        metrics: Metrics to plot (e.g., ['loss', 'acc'])
        figsize: Figure size
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    num_metrics = len(metrics)
    fig, axes = plt.subplots(1, num_metrics, figsize=figsize)

    if num_metrics == 1:
        axes = [axes]

    epochs = list(range(1, len(history["train_loss"]) + 1))

    for idx, metric in enumerate(metrics):
        ax = axes[idx]

        train_key = f"train_{metric}"
        val_key = f"val_{metric}"

        if train_key in history:
            ax.plot(epochs, history[train_key], label=f"Train {metric.upper()}", marker="o", linewidth=2)

        if val_key in history:
            # Filter out NaN values for validation (if eval_interval > 1)
            val_epochs = [e for e, v in zip(epochs, history[val_key]) if not np.isnan(v)]
            val_values = [v for v in history[val_key] if not np.isnan(v)]
            ax.plot(val_epochs, val_values, label=f"Val {metric.upper()}", marker="s", linewidth=2)

        ax.set_xlabel("Epoch", fontsize=12)
        ax.set_ylabel(metric.upper(), fontsize=12)
        ax.set_title(f"{metric.upper()} vs Epoch", fontsize=14, fontweight="bold")
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved training curves: {output_path}")


def plot_per_class_accuracy(
    per_class_acc: dict[str, float],
    output_path: Path | str,
    title: str = "Per-Class Accuracy",
    figsize: tuple = (12, 6),
):
    """
    Plot per-class accuracy as a bar chart.

    Args:
        per_class_acc: Dictionary mapping class name to accuracy
        output_path: Path to save the plot
        title: Plot title
        figsize: Figure size
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Sort by accuracy
    sorted_items = sorted(per_class_acc.items(), key=lambda x: x[1], reverse=True)
    class_names = [item[0] for item in sorted_items]
    accuracies = [item[1] for item in sorted_items]

    # Create figure
    fig, ax = plt.subplots(figsize=figsize)

    # Bar chart
    bars = ax.bar(range(len(class_names)), accuracies, color="steelblue", alpha=0.8)

    # Add value labels on bars
    for i, (bar, acc) in enumerate(zip(bars, accuracies)):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1,
            f"{acc:.1f}%",
            ha="center",
            va="bottom",
            fontsize=10,
        )

    # Labels and title
    ax.set_xlabel("Class", fontsize=12)
    ax.set_ylabel("Accuracy (%)", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_ylim(0, 105)
    ax.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved per-class accuracy plot: {output_path}")


def plot_experiment_comparison(
    results_list: list[dict],
    output_path: Path | str,
    metric: str = "accuracy",
    title: str = "Experiment Comparison",
    figsize: tuple = (10, 6),
):
    """
    Plot comparison of multiple experiments.

    Args:
        results_list: List of result dictionaries
        output_path: Path to save the plot
        metric: Metric to compare ('accuracy')
        title: Plot title
        figsize: Figure size
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if len(results_list) == 0:
        raise ValueError("results_list must contain at least one item")

    # Support both full evaluation results and saved comparison summary JSONs.
    first_result = results_list[0]
    if "experiment_name" in first_result and "overall_accuracy" in first_result:
        experiment_names = [result["experiment_name"] for result in results_list]
        accuracies = [result["overall_accuracy"] for result in results_list]
    elif "experiment" in first_result and "accuracy" in first_result:
        experiment_names = [result["experiment"] for result in results_list]
        accuracies = [result["accuracy"] for result in results_list]
    else:
        raise ValueError(
            "results_list items must contain either "
            "('experiment_name', 'overall_accuracy') or ('experiment', 'accuracy')"
        )

    # Sort by accuracy
    sorted_pairs = sorted(zip(experiment_names, accuracies), key=lambda x: x[1], reverse=True)
    experiment_names, accuracies = zip(*sorted_pairs)

    # Create figure
    fig, ax = plt.subplots(figsize=figsize)

    # Bar chart
    bars = ax.barh(range(len(experiment_names)), accuracies, color="coral", alpha=0.8)

    # Add value labels
    for i, (bar, acc) in enumerate(zip(bars, accuracies)):
        ax.text(
            bar.get_width() + 0.5,
            bar.get_y() + bar.get_height() / 2,
            f"{acc:.2f}%",
            ha="left",
            va="center",
            fontsize=11,
            fontweight="bold",
        )

    # Labels and title
    ax.set_xlabel("Accuracy (%)", fontsize=12)
    ax.set_ylabel("Experiment", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_yticks(range(len(experiment_names)))
    ax.set_yticklabels(experiment_names)
    min_accuracy = min(accuracies)
    max_accuracy = max(accuracies)
    if max_accuracy - min_accuracy <= 10:
        ax.set_xlim(max(0, min_accuracy - 1.0), min(100, max_accuracy + 1.5))
    else:
        ax.set_xlim(0, 105)
    ax.grid(True, axis="x", alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved experiment comparison plot: {output_path}")


def plot_experiment_comparison_from_json(
    comparison_json_path: Path | str,
    output_path: Path | str,
    title: str = "Experiment Comparison",
    figsize: tuple = (10, 6),
):
    """
    Plot a saved comparison summary JSON created by compare_experiments().

    Args:
        comparison_json_path: Path to the saved comparison JSON
        output_path: Path to save the plot
        title: Plot title
        figsize: Figure size
    """
    comparison_json_path = Path(comparison_json_path)
    with open(comparison_json_path, "r") as f:
        comparison = json.load(f)

    plot_experiment_comparison(
        results_list=comparison,
        output_path=output_path,
        title=title,
        figsize=figsize,
    )


def create_all_visualizations(
    history: dict,
    confusion_matrix: np.ndarray,
    per_class_acc: dict[str, float],
    class_names: list[str],
    output_dir: Path | str,
    experiment_name: str = "experiment",
):
    """
    Create all standard visualizations for an experiment.

    Args:
        history: Training history dictionary
        confusion_matrix: Confusion matrix
        per_class_acc: Per-class accuracy dictionary
        class_names: List of class names
        output_dir: Directory to save plots
        experiment_name: Name of the experiment
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"Creating Visualizations: {experiment_name}")
    print(f"{'='*60}\n")

    # Training curves
    plot_training_curves(
        history=history,
        output_path=output_dir / f"{experiment_name}_training_curves.png",
    )

    # Confusion matrix
    plot_confusion_matrix(
        confusion_matrix=confusion_matrix,
        class_names=class_names,
        output_path=output_dir / f"{experiment_name}_confusion_matrix.png",
        title=f"Confusion Matrix - {experiment_name}",
    )

    # Normalized confusion matrix
    plot_confusion_matrix(
        confusion_matrix=confusion_matrix,
        class_names=class_names,
        output_path=output_dir / f"{experiment_name}_confusion_matrix_normalized.png",
        normalize=True,
        title=f"Normalized Confusion Matrix - {experiment_name}",
    )

    # Per-class accuracy
    plot_per_class_accuracy(
        per_class_acc=per_class_acc,
        output_path=output_dir / f"{experiment_name}_per_class_accuracy.png",
        title=f"Per-Class Accuracy - {experiment_name}",
    )

    print(f"\n{'='*60}\n")


if __name__ == "__main__":
    """Test visualization functions."""
    print("Testing Visualization Functions")
    print("=" * 60)

    # Create dummy data
    num_classes = 10
    class_names = [
        "AnnualCrop",
        "Forest",
        "HerbaceousVegetation",
        "Highway",
        "Industrial",
        "Pasture",
        "PermanentCrop",
        "Residential",
        "River",
        "SeaLake",
    ]

    # Dummy confusion matrix
    cm = np.random.randint(0, 100, size=(num_classes, num_classes))
    np.fill_diagonal(cm, np.random.randint(80, 120, size=num_classes))

    # Dummy training history
    epochs = 30
    history = {
        "train_loss": [2.0 - i * 0.05 for i in range(epochs)],
        "train_acc": [30 + i * 2.0 for i in range(epochs)],
        "val_loss": [2.2 - i * 0.04 for i in range(epochs)],
        "val_acc": [28 + i * 2.1 for i in range(epochs)],
    }

    # Dummy per-class accuracy
    per_class_acc = {name: np.random.uniform(70, 95) for name in class_names}

    # Create output directory
    output_dir = Path("test_plots")
    output_dir.mkdir(exist_ok=True)

    # Test 1: Confusion matrix
    print("\n### Test 1: Confusion Matrix ###")
    plot_confusion_matrix(
        cm, class_names, output_dir / "test_confusion_matrix.png"
    )
    print("✓ Confusion matrix plot created")

    # Test 2: Training curves
    print("\n### Test 2: Training Curves ###")
    plot_training_curves(history, output_dir / "test_training_curves.png")
    print("✓ Training curves plot created")

    # Test 3: Per-class accuracy
    print("\n### Test 3: Per-Class Accuracy ###")
    plot_per_class_accuracy(per_class_acc, output_dir / "test_per_class_accuracy.png")
    print("✓ Per-class accuracy plot created")

    # Test 4: Experiment comparison
    print("\n### Test 4: Experiment Comparison ###")
    results_list = [
        {"experiment_name": "Baseline", "overall_accuracy": 85.2},
        {"experiment_name": "From Scratch", "overall_accuracy": 72.1},
        {"experiment_name": "Frozen Backbone", "overall_accuracy": 80.5},
    ]
    plot_experiment_comparison(results_list, output_dir / "test_experiment_comparison.png")
    print("✓ Experiment comparison plot created")

    print("\n" + "=" * 60)
    print(f"All visualization tests passed! Plots saved to: {output_dir}")
