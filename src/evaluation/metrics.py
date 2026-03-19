"""
Evaluation metrics for EuroSAT classification.

Includes:
- Overall accuracy
- Per-class accuracy
- Confusion matrix
- Classification report
- Model evaluation on test set
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from torch.utils.data import DataLoader
from tqdm import tqdm


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    data_loader: DataLoader,
    device: str = "cuda",
    return_predictions: bool = False,
) -> dict:
    """
    Evaluate model on a dataset.

    Args:
        model: Model to evaluate
        data_loader: DataLoader for evaluation data
        device: Device to run evaluation on
        return_predictions: If True, include predictions in output

    Returns:
        Dictionary containing:
            - accuracy: Overall accuracy (%)
            - all_labels: Ground truth labels
            - all_predictions: Model predictions
            - all_probabilities: Class probabilities (if return_predictions=True)
    """
    model.eval()
    model = model.to(device)

    all_labels = []
    all_predictions = []
    all_probabilities = []

    pbar = tqdm(data_loader, desc="Evaluating")

    for images, labels in pbar:
        images = images.to(device)
        labels = labels.to(device)

        # Forward pass
        outputs = model(images)
        probabilities = torch.softmax(outputs, dim=1)
        _, predicted = outputs.max(1)

        # Collect results
        all_labels.extend(labels.cpu().numpy())
        all_predictions.extend(predicted.cpu().numpy())

        if return_predictions:
            all_probabilities.extend(probabilities.cpu().numpy())

    # Convert to numpy arrays
    all_labels = np.array(all_labels)
    all_predictions = np.array(all_predictions)

    # Compute accuracy
    accuracy = accuracy_score(all_labels, all_predictions) * 100

    results = {
        "accuracy": accuracy,
        "all_labels": all_labels,
        "all_predictions": all_predictions,
    }

    if return_predictions:
        results["all_probabilities"] = np.array(all_probabilities)

    return results


def compute_confusion_matrix(
    labels: np.ndarray,
    predictions: np.ndarray,
    class_names: Optional[list[str]] = None,
) -> np.ndarray:
    """
    Compute confusion matrix.

    Args:
        labels: Ground truth labels
        predictions: Model predictions
        class_names: Optional list of class names

    Returns:
        Confusion matrix (N x N numpy array)
    """
    cm = confusion_matrix(labels, predictions)
    return cm


def compute_per_class_accuracy(
    labels: np.ndarray,
    predictions: np.ndarray,
    class_names: Optional[list[str]] = None,
) -> dict[str, float]:
    """
    Compute per-class accuracy.

    Args:
        labels: Ground truth labels
        predictions: Model predictions
        class_names: Optional list of class names

    Returns:
        Dictionary mapping class name/index to accuracy
    """
    cm = confusion_matrix(labels, predictions)
    per_class_acc = cm.diagonal() / cm.sum(axis=1)

    if class_names is not None:
        return {class_names[i]: acc * 100 for i, acc in enumerate(per_class_acc)}
    else:
        return {f"Class {i}": acc * 100 for i, acc in enumerate(per_class_acc)}


def generate_classification_report(
    labels: np.ndarray,
    predictions: np.ndarray,
    class_names: Optional[list[str]] = None,
    output_dict: bool = False,
) -> str | dict:
    """
    Generate detailed classification report.

    Args:
        labels: Ground truth labels
        predictions: Model predictions
        class_names: Optional list of class names
        output_dict: If True, return as dictionary instead of string

    Returns:
        Classification report (string or dictionary)
    """
    return classification_report(
        labels,
        predictions,
        target_names=class_names,
        output_dict=output_dict,
    )


def evaluate_and_save_results(
    model: nn.Module,
    test_loader: DataLoader,
    class_names: list[str],
    output_dir: Path | str,
    device: str = "cuda",
    experiment_name: str = "evaluation",
) -> dict:
    """
    Comprehensive evaluation: compute all metrics and save results.

    Args:
        model: Model to evaluate
        test_loader: Test data loader
        class_names: List of class names (e.g., ['AnnualCrop', 'Forest', ...])
        output_dir: Directory to save results
        device: Device to run evaluation on
        experiment_name: Name of the experiment

    Returns:
        Dictionary containing all evaluation results
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"Evaluating Model: {experiment_name}")
    print(f"{'='*60}\n")

    # Run evaluation
    eval_results = evaluate_model(
        model=model,
        data_loader=test_loader,
        device=device,
        return_predictions=True,
    )

    labels = eval_results["all_labels"]
    predictions = eval_results["all_predictions"]
    probabilities = eval_results["all_probabilities"]

    # Compute metrics
    accuracy = eval_results["accuracy"]
    cm = compute_confusion_matrix(labels, predictions, class_names)
    per_class_acc = compute_per_class_accuracy(labels, predictions, class_names)
    report_dict = generate_classification_report(
        labels, predictions, class_names, output_dict=True
    )
    report_str = generate_classification_report(
        labels, predictions, class_names, output_dict=False
    )

    # Print results
    print(f"Overall Accuracy: {accuracy:.2f}%\n")
    print("Per-Class Accuracy:")
    for class_name, acc in per_class_acc.items():
        print(f"  {class_name:25s}: {acc:.2f}%")
    print(f"\nClassification Report:\n{report_str}")

    # Prepare results dictionary
    results = {
        "experiment_name": experiment_name,
        "overall_accuracy": accuracy,
        "per_class_accuracy": per_class_acc,
        "classification_report": report_dict,
        "confusion_matrix": cm.tolist(),
        "class_names": class_names,
    }

    # Save results as JSON
    results_json_path = output_dir / f"{experiment_name}_results.json"
    with open(results_json_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved results to: {results_json_path}")

    # Save predictions
    predictions_path = output_dir / f"{experiment_name}_predictions.npz"
    np.savez(
        predictions_path,
        labels=labels,
        predictions=predictions,
        probabilities=probabilities,
    )
    print(f"Saved predictions to: {predictions_path}")

    # Save confusion matrix as CSV
    cm_path = output_dir / f"{experiment_name}_confusion_matrix.csv"
    np.savetxt(cm_path, cm, delimiter=",", fmt="%d")
    print(f"Saved confusion matrix to: {cm_path}")

    print(f"\n{'='*60}\n")

    return results


def compare_experiments(
    results_list: list[dict],
    output_path: Path | str,
) -> None:
    """
    Compare results from multiple experiments.

    Args:
        results_list: List of result dictionaries from evaluate_and_save_results
        output_path: Path to save comparison report
    """
    output_path = Path(output_path)

    print(f"\n{'='*60}")
    print("Experiment Comparison")
    print(f"{'='*60}\n")

    # Create comparison table
    comparison = []
    for result in results_list:
        exp_name = result["experiment_name"]
        accuracy = result["overall_accuracy"]
        comparison.append({
            "experiment": exp_name,
            "accuracy": accuracy,
        })

    # Sort by accuracy
    comparison.sort(key=lambda x: x["accuracy"], reverse=True)

    # Print comparison
    print(f"{'Experiment':<40s} | {'Accuracy':>10s}")
    print("-" * 60)
    for item in comparison:
        print(f"{item['experiment']:<40s} | {item['accuracy']:>9.2f}%")

    # Per-class comparison
    print(f"\nPer-Class Accuracy Comparison:")
    print(f"{'Class':<25s} | ", end="")
    for result in results_list:
        print(f"{result['experiment_name']:<12s} | ", end="")
    print()
    print("-" * (25 + 15 * len(results_list)))

    # Get all class names from first result
    class_names = results_list[0]["class_names"]
    for class_name in class_names:
        print(f"{class_name:<25s} | ", end="")
        for result in results_list:
            acc = result["per_class_accuracy"].get(class_name, 0.0)
            print(f"{acc:>11.2f}% | ", end="")
        print()

    # Save comparison
    with open(output_path, "w") as f:
        json.dump(comparison, f, indent=2)
    print(f"\nSaved comparison to: {output_path}")

    print(f"\n{'='*60}\n")


if __name__ == "__main__":
    """Test metrics computation."""
    print("Testing Evaluation Metrics")
    print("=" * 60)

    # Create dummy data
    num_samples = 100
    num_classes = 10
    labels = np.random.randint(0, num_classes, size=num_samples)
    predictions = np.random.randint(0, num_classes, size=num_samples)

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

    # Test confusion matrix
    print("\n### Test 1: Confusion Matrix ###")
    cm = compute_confusion_matrix(labels, predictions, class_names)
    print(f"Confusion matrix shape: {cm.shape}")
    assert cm.shape == (num_classes, num_classes), "Wrong shape!"
    print("✓ Confusion matrix computation works")

    # Test per-class accuracy
    print("\n### Test 2: Per-Class Accuracy ###")
    per_class_acc = compute_per_class_accuracy(labels, predictions, class_names)
    print(f"Number of classes: {len(per_class_acc)}")
    for class_name, acc in list(per_class_acc.items())[:3]:
        print(f"  {class_name}: {acc:.2f}%")
    assert len(per_class_acc) == num_classes, "Wrong number of classes!"
    print("✓ Per-class accuracy computation works")

    # Test classification report
    print("\n### Test 3: Classification Report ###")
    report_str = generate_classification_report(labels, predictions, class_names)
    print(report_str[:200] + "...")
    print("✓ Classification report generation works")

    print("\n" + "=" * 60)
    print("All metric tests passed!")
