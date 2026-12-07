"""
Two-Branch ResNet50 Detection Head for Causal Ablation Study (No Vessel Branch):
- Branch 1: Global Retinal Context (I_orig)
- Branch 2: Local Optic Disc Context (I_OD = I_orig * M_OD)
- Fusion: Elementwise Average Pooling (f_orig + f_od) / 2 -> Dropout(0.4) -> FC (Normal vs Glaucoma)
"""

import torch
import torch.nn as nn
from torchvision.models import resnet50, ResNet50_Weights


class TwoBranchResNet50(nn.Module):
    """
    Dua cabang ResNet50 independen untuk ablasi kausal tanpa cabang pembuluh darah:
    1. Konteks global retina (I_orig)
    2. Konteks lokal Optic Disc (I_OD)
    """
    def __init__(self, num_classes: int = 2, pretrained: bool = True, dropout: float = 0.4):
        super().__init__()
        weights = ResNet50_Weights.DEFAULT if pretrained else None

        self.branch_orig = resnet50(weights=weights)
        self.branch_od = resnet50(weights=weights)

        self.feature_dim = self.branch_orig.fc.in_features  # 2048
        self.branch_orig.fc = nn.Identity()
        self.branch_od.fc = nn.Identity()

        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(self.feature_dim, num_classes)
        )

    def extract_features(self, I_orig: torch.Tensor, I_od: torch.Tensor):
        f_orig = self.branch_orig(I_orig)  # [B, 2048]
        f_od = self.branch_od(I_od)        # [B, 2048]
        return f_orig, f_od

    def forward(self, I_orig: torch.Tensor, I_od: torch.Tensor) -> torch.Tensor:
        f_orig, f_od = self.extract_features(I_orig, I_od)
        f_fused = (f_orig + f_od) / 2.0
        logits = self.classifier(f_fused)
        return logits
