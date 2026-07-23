"""
Model definition for Steel Surface Defect Classification.

Uses a fine-tuned ResNet18 with pre-trained ImageNet weights.
The original 1000-class head is replaced with a small bottleneck
classifier for 6 defect classes.
"""

import torch
import torch.nn as nn
import torchvision.models as models


class SteelDefectClassifier(nn.Module):
    """
    Fine-tuned ResNet18 for Steel Surface Defect Classification.

    Architecture:
        ResNet18 backbone (pretrained on ImageNet)
        └── Custom Head: Linear(512→256) → BN → ReLU → Dropout(0.3) → Linear(256→6)

    Supports discriminative learning rates via get_param_groups():
        - Backbone: low LR (preserves learned edge/texture features)
        - Head: high LR (learns steel defect patterns quickly)
    """

    def __init__(self, num_classes: int = 6):
        super(SteelDefectClassifier, self).__init__()

        # Load pretrained ResNet18 backbone
        weights = models.ResNet18_Weights.DEFAULT
        self.backbone = models.resnet18(weights=weights)

        # Original fc layer input dimension
        in_features = self.backbone.fc.in_features  # 512 for ResNet18
        self.feature_dim = in_features

        # Replace classification head with a small bottleneck
        self.backbone.fc = nn.Sequential(
            nn.Linear(in_features, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def get_param_groups(self, head_lr: float, backbone_lr: float):
        """
        Returns parameter groups with discriminative learning rates.

        The pretrained backbone uses a lower LR to preserve ImageNet features
        (edges, textures — highly useful for surface defect detection).
        The randomly-initialized head uses a higher LR to converge quickly.
        """
        head_params = list(self.backbone.fc.parameters())
        head_param_ids = set(id(p) for p in head_params)
        backbone_params = [
            p for p in self.backbone.parameters() if id(p) not in head_param_ids
        ]

        return [
            {"params": backbone_params, "lr": backbone_lr},
            {"params": head_params, "lr": head_lr},
        ]


def create_model(num_classes: int = 6) -> SteelDefectClassifier:
    """Factory function to build the steel defect classifier."""
    return SteelDefectClassifier(num_classes=num_classes)


def load_model_from_checkpoint(checkpoint_path: str, device=None):
    """
    Load a trained model from a checkpoint file.

    Returns:
        (model, checkpoint_dict)
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    class_names = checkpoint["class_names"]
    num_classes = len(class_names)

    model = create_model(num_classes=num_classes)
    model.load_state_dict(checkpoint["state_dict"])
    model = model.to(device)
    model.eval()

    return model, checkpoint


if __name__ == "__main__":
    # Quick sanity check
    dummy_input = torch.randn(2, 3, 224, 224)

    model = create_model(num_classes=6)
    output = model(dummy_input)
    print(f"Model Output Shape: {output.shape}")  # Expected: (2, 6)

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total Parameters:     {total_params:,}")
    print(f"Trainable Parameters: {trainable_params:,}")
