"""Create a tiny fake dataset so the training code can be tested before real data is ready.

Member 2: Syafiq - Main AI model (U-Net with ResNet-34)

    python -m training.make_dummy_data --out data/dummy
    python -m training.train --data-root data/dummy --epochs 2 --batch-size 2 --pretrained false --num-workers 0
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/dummy")
    p.add_argument("--size", type=int, default=512)
    p.add_argument("--n", type=int, default=4)
    a = p.parse_args()
    rng = np.random.default_rng(0)
    for split in ("train", "val", "test"):
        (Path(a.out) / split / "images").mkdir(parents=True, exist_ok=True)
        (Path(a.out) / split / "masks").mkdir(parents=True, exist_ok=True)
        for i in range(a.n):
            img = rng.integers(0, 256, (a.size, a.size, 3), dtype=np.uint8)
            mask = rng.integers(0, 5, (a.size, a.size), dtype=np.uint8)
            Image.fromarray(img).save(Path(a.out) / split / "images" / f"{i:04d}.png")
            Image.fromarray(mask).save(Path(a.out) / split / "masks" / f"{i:04d}.png")
    print(f"Dummy data written to {a.out}")


if __name__ == "__main__":
    main()
