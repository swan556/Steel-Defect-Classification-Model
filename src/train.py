"""
Training pipeline for Steel Surface Defect Classification.

Features:
- Discriminative learning rates (backbone lr/10, head lr)
- CosineAnnealingLR for smooth convergence
- Class-weighted CrossEntropyLoss with label smoothing
- AMP mixed precision on CUDA
- Gradient clipping (max_norm=1.0)
- Early stopping with configurable patience
"""

import os
import sys
import time
import random
import argparse
from pathlib import Path
from typing import Tuple

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.amp import autocast, GradScaler
from tqdm import tqdm

try:
    from .dataset import create_dataloaders
    from .model import create_model
except ImportError:
    from dataset import create_dataloaders
    from model import create_model


def train_one_epoch(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
    scaler: GradScaler = None,
) -> Tuple[float, float]:
    """
    Executes one epoch of training.

    Supports AMP mixed precision via scaler and gradient clipping.
    """
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    use_amp = scaler is not None and device.type == "cuda"

    progress_bar = tqdm(dataloader, desc="Training", leave=False)
    for images, labels in progress_bar:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()

        with autocast(device_type=device.type, enabled=use_amp):
            outputs = model(images)
            loss = criterion(outputs, labels)

        if use_amp:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

        current_acc = (correct / total) * 100.0
        current_loss = running_loss / total
        progress_bar.set_postfix({"loss": f"{current_loss:.4f}", "acc": f"{current_acc:.2f}%"})

    epoch_loss = running_loss / total
    epoch_acc = (correct / total) * 100.0
    return epoch_loss, epoch_acc


def validate(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float]:
    """Evaluates model on validation/test set. No gradients computed."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in dataloader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    epoch_loss = running_loss / total
    epoch_acc = (correct / total) * 100.0
    return epoch_loss, epoch_acc


def run_training(
    data_dir: str = "data/NEU-CLS",
    epochs: int = 30,
    batch_size: int = 32,
    lr: float = 3e-4,
    checkpoint_dir: str = "checkpoints",
    seed: int = 42,
    patience: int = 10,
):
    """
    Complete training pipeline for steel defect classification.

    Key features:
    - Discriminative LR: backbone lr/10, head lr
    - CosineAnnealingLR scheduler
    - Class-weighted CrossEntropyLoss + label smoothing (0.1)
    - AMP mixed precision on CUDA
    - Early stopping with configurable patience
    """
    torch.manual_seed(seed)
    random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("\n" + "=" * 60)
    print("  STEEL DEFECT CLASSIFIER — TRAINING PIPELINE")
    print("=" * 60)
    print(f"  Device:        {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")
    print(f"  Epochs:        {epochs}")
    print(f"  Batch Size:    {batch_size}")
    print(f"  Learning Rate: {lr} (backbone: {lr/10:.1e})")
    print(f"  Patience:      {patience}")
    print("=" * 60 + "\n")

    # 1. Create DataLoaders
    train_loader, val_loader, test_loader, class_names, idx_to_class, class_weights = (
        create_dataloaders(data_dir=data_dir, batch_size=batch_size, seed=seed)
    )

    num_classes = len(class_names)
    class_weights = class_weights.to(device)

    # 2. Build model
    model = create_model(num_classes=num_classes)
    model = model.to(device)

    # 3. Loss function with class weights and label smoothing
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.1)

    # 4. Optimizer with discriminative learning rates
    param_groups = model.get_param_groups(head_lr=lr, backbone_lr=lr / 10)
    optimizer = optim.AdamW(param_groups, weight_decay=1e-4)
    print(f"  Discriminative LR: backbone={lr/10:.1e}, head={lr:.1e}")

    # 5. Cosine Annealing LR Scheduler
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    # 6. AMP GradScaler (CUDA only)
    scaler = GradScaler() if device.type == "cuda" else None
    if scaler:
        print("  AMP Mixed Precision: Enabled")

    # 7. Checkpoint setup
    ckpt_path = Path(checkpoint_dir)
    ckpt_path.mkdir(parents=True, exist_ok=True)
    best_model_file = ckpt_path / "best_model.pth"

    best_val_acc = 0.0
    epochs_no_improve = 0
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

    start_time = time.time()

    for epoch in range(1, epochs + 1):
        print(f"Epoch [{epoch}/{epochs}]")

        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device, scaler
        )
        val_loss, val_acc = validate(model, val_loader, criterion, device)

        scheduler.step()
        current_lr = optimizer.param_groups[0]["lr"]

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(f"  Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.2f}% | LR: {current_lr:.6f}")

        # Checkpointing
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            epochs_no_improve = 0
            checkpoint_data = {
                "epoch": epoch,
                "state_dict": model.state_dict(),
                "best_val_acc": best_val_acc,
                "class_names": class_names,
                "idx_to_class": idx_to_class,
                "num_classes": num_classes,
            }
            torch.save(checkpoint_data, best_model_file)
            print(f"  -> Best model saved! (Val Acc: {best_val_acc:.2f}%) -> {best_model_file.name}")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"  Early stopping triggered after {patience} epochs with no improvement.")
                break

        print("-" * 60)

    total_time = time.time() - start_time
    print(f"\nTraining Complete in {total_time/60:.2f} minutes!")
    print(f"Best Validation Accuracy: {best_val_acc:.2f}%")
    print(f"Checkpoint saved at: {best_model_file.resolve()}\n")

    return model, history, best_model_file


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Steel Defect Classifier")
    parser.add_argument("--data_dir", type=str, default="data/NEU-CLS")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--patience", type=int, default=10, help="Early stopping patience")
    args = parser.parse_args()

    run_training(
        data_dir=args.data_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        patience=args.patience,
    )
