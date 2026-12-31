# Learning rate comparison (batch size 4)

Member 2: Syafiq - Main AI model (U-Net with ResNet-34)

Three initial learning rates, with the same model, data, loss, seed and batch size 4. Scores are validation mIoU.

| Learning rate | Best in first 10 epochs | Best overall | Epochs run | Trained by |
|---|---|---|---|---|
| 0.001 | 0.715 | 0.755 (epoch 18) | 19 (not finished) | Member 4: Yiel |
| **0.0001 (chosen)** | 0.806 | **0.840 (epoch 34)** | 44 (early stopping) | Member 2: Syafiq |
| 0.00001 | 0.810 | 0.830 (epoch 46) | 50 (maximum) | Member 2: Syafiq |

The final model stays at learning rate 0.0001 and batch size 4: `results/unet_resnet34/best_model.pth`.

## Limits of this comparison

- The 0.001 run ended at epoch 19, so 0.755 may not be its final best score.
- Each rate was trained once, and 0.0001 beats 0.00001 by only 0.010, so it is only slightly better.
- The 0.001 run switched to full precision (FP32) for validation, while the other two used mixed precision. The effect appears small: recalculating epoch 5 in FP32 changed its mIoU by 0.003.

## Files

- `history_lr_0.00001.csv`: per-epoch results for 0.00001. The learning rate column drops because the rate is halved when validation mIoU stops improving.
- The history for 0.0001 is in `results/unet_resnet34/history.csv`.
