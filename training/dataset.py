"""Dataset that reads Member 1's preprocessed 512 x 512 patches.

Member 2: Syafiq - Main AI model (U-Net with ResNet-34)

Expected layout (change the folder names with arguments if Member 1 uses others):

    data_root/
        train/images/xxx.png   train/masks/xxx.png
        val/images/...         val/masks/...
        test/images/...        test/masks/...

* Images: RGB .png/.jpg/.tif, or .npy arrays shaped (H, W, 3) or (3, H, W).
* Masks: single channel with values 0..4 (the five target classes), same file stem
  as the image. 255 = ignore (e.g. LoveDA "no-data"). .npy masks are fine too.
* If Member 1 already normalised the images and saved them as float .npy,
  pass normalize=False so they are not normalised twice.
"""
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
IMG_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".npy"}


def _load_array(path: Path) -> np.ndarray:
    if path.suffix == ".npy":
        return np.load(path)
    return np.array(Image.open(path))


def _find_mask(mask_dir: Path, stem: str) -> Path:
    for ext in (".png", ".tif", ".tiff", ".npy"):
        p = mask_dir / f"{stem}{ext}"
        if p.exists():
            return p
    raise FileNotFoundError(f"No mask for '{stem}' in {mask_dir}")


class SegPatchDataset(Dataset):
    def __init__(self, data_root: str, split: str, image_dir: str = "images", mask_dir: str = "masks",
                 normalize: bool = True, augment: bool = False):
        split_dir = Path(data_root) / split
        self.image_dir = split_dir / image_dir
        self.mask_dir = split_dir / mask_dir
        self.images = sorted(p for p in self.image_dir.iterdir() if p.suffix.lower() in IMG_EXTS)
        if not self.images:
            raise FileNotFoundError(f"No images found in {self.image_dir}")
        self.normalize = normalize
        self.augment = augment

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int):
        img_path = self.images[idx]
        img = _load_array(img_path)
        mask = _load_array(_find_mask(self.mask_dir, img_path.stem)).astype(np.int64)
        if mask.ndim == 3:
            mask = mask[..., 0]

        if img.ndim == 3 and img.shape[0] == 3 and img.shape[-1] != 3:  # CHW -> HWC
            img = img.transpose(1, 2, 0)
        img = img[..., :3].astype(np.float32)
        if self.normalize:
            if img.max() > 1.0:
                img = img / 255.0
            img = (img - IMAGENET_MEAN) / IMAGENET_STD

        # Light, label-safe augmentation (Member 1 may already augment offline).
        if self.augment:
            if np.random.rand() < 0.5:
                img, mask = img[:, ::-1], mask[:, ::-1]
            if np.random.rand() < 0.5:
                img, mask = img[::-1], mask[::-1]
            k = np.random.randint(4)
            img, mask = np.rot90(img, k), np.rot90(mask, k)

        img_t = torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1)))
        mask_t = torch.from_numpy(np.ascontiguousarray(mask))
        return img_t, mask_t
