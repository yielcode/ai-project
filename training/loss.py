"""Cross-Entropy + Dice loss for multi-class segmentation.

Member 2: Syafiq - Main AI model (U-Net with ResNet-34)
"""
import segmentation_models_pytorch as smp
import torch
import torch.nn as nn


class CEDiceLoss(nn.Module):
    """loss = ce_weight * CrossEntropy + dice_weight * Dice.

    CE keeps per-pixel classification sharp; Dice helps with class imbalance
    (e.g. small water or barren areas). Pixels equal to ignore_index are skipped by both.
    """

    def __init__(self, ce_weight: float = 1.0, dice_weight: float = 1.0,
                 ignore_index: int = 255, class_weights: torch.Tensor | None = None):
        super().__init__()
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight
        self.ce = nn.CrossEntropyLoss(weight=class_weights, ignore_index=ignore_index)
        self.dice = smp.losses.DiceLoss(mode="multiclass", from_logits=True, ignore_index=ignore_index)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if not (target != self.ce.ignore_index).any():  # batch fully ignored: CE would be NaN
            return logits.sum() * 0.0
        return self.ce_weight * self.ce(logits, target) + self.dice_weight * self.dice(logits, target)
