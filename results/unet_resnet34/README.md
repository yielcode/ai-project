# U-Net (ResNet-34) trained model

Member 2: Syafiq - Main AI model (U-Net with ResNet-34)

| File | What it is |
|---|---|
| `best_model.pth` | Trained weights with the best validation mIoU (epoch 34) |
| `history.csv` | Per-epoch train/val loss, val mIoU, pixel accuracy and per-class IoU |
| `config.json` | Training settings used |
| `train_log.txt` | Full training log |

## Training setup

- U-Net, ResNet-34 encoder pretrained on ImageNet, 5 output classes
- Loss: Cross-Entropy + Dice (ignore index 255); optimiser: Adam, lr 1e-4, halved when val mIoU plateaus
- Batch size 4, 512 x 512 patches, Member 1's data loader and clean patch manifest
- Up to 50 epochs; early stopping after 10 epochs without val mIoU gain (stopped after epoch 44)
- GPU: NVIDIA RTX 3050 Ti Laptop (4 GB), about 12 to 15 minutes per epoch

## Validation results (best epoch 34)

| Metric | Value |
|---|---|
| mIoU | 0.840 |
| Pixel accuracy | 93.5% |
| IoU vegetation | 0.914 |
| IoU water | 0.837 |
| IoU roads | 0.852 |
| IoU buildings | 0.911 |
| IoU bare soil | 0.688 |

Test-set scores are computed in the evaluation part (Member 3).

## Use it

```python
from PIL import Image
from models.unet import load_unet, predict_mask

model = load_unet("results/unet_resnet34/best_model.pth")       # add device="cuda" for GPU
mask = predict_mask(model, Image.open("image.png"))              # (H, W) class ids 0..4
```

Classes: 0 vegetation, 1 water, 2 roads, 3 buildings, 4 bare soil.
