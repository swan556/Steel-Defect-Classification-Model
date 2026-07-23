"""
Dataset and DataLoader factory for NEU Surface Defect Classification.

Handles:
- Training/validation/test splits (70/15/15, stratified)
- Manufacturing-appropriate data augmentation (rotation, flip, brightness)
- Grayscale → 3-channel conversion for ResNet compatibility
- Inverse-frequency class weights for balanced loss
"""

import os
from collections import Counter
from pathlib import Path
from typing import Tuple, List, Dict

import torch
from torch.utils.data import DataLoader, Dataset, Subset
import torchvision.transforms as transforms
from torchvision.datasets import ImageFolder
from PIL import Image
import numpy as np

# ImageNet normalization (required for pre-trained ResNet)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_transforms(img_size: int = 224) -> Tuple[transforms.Compose, transforms.Compose]:
    """
    Returns training and validation/test transform pipelines.

    Training augmentations are designed for steel surface inspection:
    - RandomResizedCrop: Simulates varying inspection distances
    - Flips & Rotation: Defects have no preferred orientation
    - ColorJitter: Simulates varying lighting on the production line
    - GaussianBlur: Simulates slight camera defocus
    """
    train_transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=3),  # NEU images are grayscale
        transforms.RandomResizedCrop(img_size, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.5)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        transforms.RandomErasing(p=0.1, scale=(0.02, 0.1)),
    ])

    val_test_transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    return train_transform, val_test_transform


class TransformedDataset(Dataset):
    """Wrapper to apply split-specific transforms to a Subset of ImageFolder."""

    def __init__(self, subset: Subset, transform=None):
        self.subset = subset
        self.transform = transform

    def __getitem__(self, index):
        x, y = self.subset[index]
        if isinstance(x, Image.Image):
            x = x.convert("L")  # Ensure grayscale consistency
        if self.transform:
            x = self.transform(x)
        return x, y

    def __len__(self):
        return len(self.subset)


def stratified_split(dataset: ImageFolder, train_ratio=0.7, val_ratio=0.15, seed=42):
    """
    Performs stratified train/val/test split to preserve class distribution.

    With only 300 images per class, a random split could create class imbalance
    in small splits. Stratified splitting ensures each split has proportional
    representation of all 6 defect types.
    """
    np.random.seed(seed)
    targets = np.array(dataset.targets)
    classes = np.unique(targets)

    train_indices, val_indices, test_indices = [], [], []

    for cls in classes:
        cls_indices = np.where(targets == cls)[0]
        np.random.shuffle(cls_indices)

        n = len(cls_indices)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)

        train_indices.extend(cls_indices[:n_train])
        val_indices.extend(cls_indices[n_train:n_train + n_val])
        test_indices.extend(cls_indices[n_train + n_val:])

    return train_indices, val_indices, test_indices


def create_dataloaders(
    data_dir: str = "data/NEU-CLS",
    batch_size: int = 32,
    img_size: int = 224,
    num_workers: int = 4,
    seed: int = 42,
) -> Tuple[DataLoader, DataLoader, DataLoader, List[str], Dict[int, str], torch.Tensor]:
    """
    Creates train, validation, and test DataLoaders from the NEU-CLS directory.

    Returns:
        (train_loader, val_loader, test_loader, class_names, idx_to_class, class_weights)
    """
    data_path = Path(data_dir)
    if not data_path.exists():
        raise FileNotFoundError(
            f"Data directory '{data_dir}' not found. Run 'python download_data.py' first."
        )

    train_tf, val_tf = get_transforms(img_size=img_size)

    # Load raw dataset without transforms (applied per-split via wrapper)
    raw_dataset = ImageFolder(root=str(data_path), transform=None)
    class_names = raw_dataset.classes
    idx_to_class = {v: k for k, v in raw_dataset.class_to_idx.items()}

    # Stratified split (70/15/15)
    train_idx, val_idx, test_idx = stratified_split(raw_dataset, seed=seed)

    train_subset = Subset(raw_dataset, train_idx)
    val_subset = Subset(raw_dataset, val_idx)
    test_subset = Subset(raw_dataset, test_idx)

    # Wrap subsets with split-specific transforms
    train_dataset = TransformedDataset(train_subset, transform=train_tf)
    val_dataset = TransformedDataset(val_subset, transform=val_tf)
    test_dataset = TransformedDataset(test_subset, transform=val_tf)

    pin_mem = torch.cuda.is_available()

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=pin_mem
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin_mem
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin_mem
    )

    # Inverse-frequency class weights for balanced CrossEntropyLoss
    label_counts = Counter(raw_dataset.targets)
    num_samples = len(raw_dataset)
    num_classes = len(class_names)
    class_weights = torch.zeros(num_classes)
    for cls_idx in range(num_classes):
        count = label_counts.get(cls_idx, 1)
        class_weights[cls_idx] = num_samples / (num_classes * count)

    print(f"DataLoaders Created:")
    print(f"  Classes ({num_classes}): {class_names}")
    print(f"  Train: {len(train_dataset)} samples ({len(train_loader)} batches)")
    print(f"  Val:   {len(val_dataset)} samples ({len(val_loader)} batches)")
    print(f"  Test:  {len(test_dataset)} samples ({len(test_loader)} batches)")
    print(f"  Class weight range: [{class_weights.min():.3f}, {class_weights.max():.3f}]")

    return train_loader, val_loader, test_loader, class_names, idx_to_class, class_weights


def denormalize_image(tensor: torch.Tensor) -> torch.Tensor:
    """Reverses ImageNet normalization for visualization."""
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    return tensor * std + mean


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="data/NEU-CLS")
    args = parser.parse_args()

    if os.path.exists(args.data_dir):
        train_ld, val_ld, test_ld, classes, idx_map, weights = create_dataloaders(
            args.data_dir, batch_size=16
        )
        batch_imgs, batch_lbls = next(iter(train_ld))
        print(f"\nSample batch — images: {batch_imgs.shape}, labels: {batch_lbls.shape}")
    else:
        print(f"Data directory '{args.data_dir}' not found. Run download_data.py first.")
