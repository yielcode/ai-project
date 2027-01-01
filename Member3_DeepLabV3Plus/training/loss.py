"""
Cross-Entropy + Dice Loss for DeepLabV3+.
Member 3: Kuggan
"""

import torch
import torch.nn as nn
import segmentation_models_pytorch as smp


class CEDiceLoss(nn.Module):

    def __init__(
        self,
        ce_weight=1.0,
        dice_weight=1.0,
        ignore_index=255,
        class_weights=None
    ):
        super().__init__()

        self.ce_weight = ce_weight
        self.dice_weight = dice_weight

        self.ce = nn.CrossEntropyLoss(
            weight=class_weights,
            ignore_index=ignore_index
        )

        self.dice = smp.losses.DiceLoss(
            mode="multiclass",
            from_logits=True,
            ignore_index=ignore_index
        )

    def forward(self, logits, target):

        if not (target != self.ce.ignore_index).any():
            return logits.sum() * 0.0

        return (
            self.ce_weight * self.ce(logits, target)
            + self.dice_weight * self.dice(logits, target)
        )
