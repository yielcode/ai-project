# U-Net (ResNet-34) — Member 2: main AI model

**Author: Syafiq (Member 2)**

U-Net with an ImageNet-pretrained ResNet-34 encoder, 5 output classes, trained with
Cross-Entropy + Dice loss and the Adam optimiser. Saves the best weights (by validation
mIoU) and the full training history.

## Files

| File | What it does |
|---|---|
| `models/unet.py` | `build_unet()` builds the model, `load_unet()` loads trained weights, `predict_mask()` segments one image (for the dashboard) |
| `training/loss.py` | `CEDiceLoss`: CE + Dice, ignores label 255 |
| `training/dataset.py` | Reads the preprocessed 512x512 patches (`train/val/test` × `images/masks`) |
| `training/train.py` | Training loop, validation mIoU, checkpoints, history, early stopping |
| `training/make_dummy_data.py` | Fake data to test the pipeline before real data is ready |

## Setup

```bash
pip install -r requirements.txt
# with an NVIDIA GPU, install the CUDA build of torch from https://pytorch.org first
```

## Train on Member 1's dataset (recommended)

Unzip `Member1_Final_Handover.zip` anywhere, then from the repo root:

```bash
pip install albumentations pandas
python -m training.train --member1-dir "D:/path/to/Member1_Final_Handover" --epochs 50 --lr 1e-4 --batch-size 4
```

If training stops (laptop restart, crash), run the same command again with `--resume true`
and it continues from the last finished epoch.

This uses her `LoveDADataset` and `clean_patch_manifest.csv`, so normalisation, augmentation
and the excluded fully-ignored patches are exactly the same as for the DeepLabV3+ baseline.
Classes: 0 vegetation, 1 water, 2 roads, 3 buildings, 4 bare soil, 255 ignored.

## Plain folder layout (alternative)

```
data/processed/
  train/images/*.png   train/masks/*.png
  val/images/*.png     val/masks/*.png
  test/images/*.png    test/masks/*.png
```

Masks hold class ids 0–4 with the same file name as the image; 255 means "ignore".
If images are saved already normalised as float `.npy`, add `--normalize false`.

## Train

Run from the repo root:

```bash
python -m training.train --data-root data/processed --epochs 50 --lr 1e-4 --batch-size 8
```

Every setting in `TrainConfig` is also a flag (`python -m training.train -h`).
Outputs go to `runs/unet_lr{lr}_bs{bs}/`: `best_model.pth`, `last_model.pth`,
`history.csv`, `history.json`, `config.json`.

## Grid search (with Member 4)

```python
from training.train import TrainConfig, train

results = []
for lr in [1e-3, 3e-4, 1e-4]:
    for bs in [4, 8, 16]:
        r = train(TrainConfig(member1_dir="D:/path/to/Member1_Final_Handover", lr=lr, batch_size=bs, epochs=20))
        results.append((lr, bs, r["best_val_miou"]))
print(max(results, key=lambda t: t[2]))   # best config by validation mIoU
```

## Use in the dashboard (Member 5)

```python
from PIL import Image
from models.unet import load_unet, predict_mask

model = load_unet("runs/unet_lr0.0001_bs8/best_model.pth")
mask = predict_mask(model, Image.open("upload.png"))   # (H, W) class ids 0..4
```

## Quick smoke test (no real data needed)

```bash
python -m training.make_dummy_data --out data/dummy
python -m training.train --data-root data/dummy --epochs 2 --batch-size 2 --pretrained false --num-workers 0
```
