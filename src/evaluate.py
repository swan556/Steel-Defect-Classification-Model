"""
Evaluation pipeline for Steel Surface Defect Classification.

Generates:
- Test accuracy and per-class classification report
- Confusion matrix heatmap (saved to reports/)
- Sample predictions grid (saved to reports/)
"""

import argparse
from pathlib import Path

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

try:
    from .dataset import create_dataloaders, denormalize_image
    from .model import load_model_from_checkpoint
except ImportError:
    from dataset import create_dataloaders, denormalize_image
    from model import load_model_from_checkpoint


def evaluate_model(
    checkpoint_path: str,
    data_dir: str = "data/NEU-CLS",
    batch_size: int = 32,
    reports_dir: str = "reports",
):
    """
    Evaluates saved model on the test split and generates diagnostic visualizations.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading checkpoint: {checkpoint_path}")

    # Load model
    model, checkpoint = load_model_from_checkpoint(checkpoint_path, device)
    class_names = checkpoint["class_names"]

    # Create test loader
    _, _, test_loader, _, _, _ = create_dataloaders(data_dir=data_dir, batch_size=batch_size)

    # Collect predictions
    all_preds = []
    all_targets = []
    all_imgs = []

    print("Running inference on test set...")
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            outputs = model(images)
            _, preds = torch.max(outputs, 1)

            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(labels.numpy())

            if len(all_imgs) < 16:
                for img in images.cpu():
                    all_imgs.append(img)

    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)

    # Overall accuracy
    acc = np.mean(all_preds == all_targets) * 100.0
    print("\n" + "=" * 50)
    print("  TEST SET EVALUATION RESULTS")
    print("=" * 50)
    print(f"  Overall Test Accuracy: {acc:.2f}%")
    print("-" * 50)

    # Per-class classification report
    report = classification_report(
        all_targets, all_preds, target_names=class_names, zero_division=0
    )
    print("\nClassification Report:\n")
    print(report)

    # Save reports
    out_dir = Path(reports_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Confusion Matrix
    cm = confusion_matrix(all_targets, all_preds)
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=class_names, yticklabels=class_names,
    )
    plt.title(f"Confusion Matrix — Test Accuracy: {acc:.2f}%")
    plt.xlabel("Predicted Class")
    plt.ylabel("True Class")
    plt.xticks(rotation=45, ha="right", fontsize=10)
    plt.yticks(rotation=0, fontsize=10)
    plt.tight_layout()

    cm_file = out_dir / "confusion_matrix.png"
    plt.savefig(cm_file, dpi=300)
    plt.close()
    print(f"Saved Confusion Matrix -> {cm_file}")

    # 2. Sample Predictions Grid
    n_samples = min(16, len(all_imgs))
    plt.figure(figsize=(12, 12))
    for i in range(n_samples):
        plt.subplot(4, 4, i + 1)
        img = denormalize_image(all_imgs[i]).numpy().transpose((1, 2, 0))
        img = np.clip(img, 0, 1)

        true_label = class_names[all_targets[i]]
        pred_label = class_names[all_preds[i]]

        color = "green" if true_label == pred_label else "red"
        plt.imshow(img)
        plt.title(f"T: {true_label}\nP: {pred_label}", color=color, fontsize=9)
        plt.axis("off")

    plt.suptitle("Sample Predictions (Green=Correct, Red=Wrong)", fontsize=14)
    plt.tight_layout()
    samples_file = out_dir / "sample_predictions.png"
    plt.savefig(samples_file, dpi=300)
    plt.close()
    print(f"Saved Sample Predictions -> {samples_file}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint", type=str, required=True, help="Path to model .pth file"
    )
    parser.add_argument("--data_dir", type=str, default="data/NEU-CLS")
    args = parser.parse_args()

    evaluate_model(args.checkpoint, args.data_dir)
