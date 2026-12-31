"""Train U-Net (ResNet-34) with CE + Dice loss and Adam.

Member 2: Syafiq - Main AI model (U-Net with ResNet-34)

Command line, using Member 1's handover folder (recommended, same data pipeline as DeepLabV3+):
    python -m training.train --member1-dir "D:/path/Member1_Final_Handover" --epochs 50 --lr 1e-4 --batch-size 4

Command line, using a plain train/val/test folder of images and masks:
    python -m training.train --data-root data/processed --epochs 50 --lr 1e-4 --batch-size 8

From Python (e.g. Member 4's grid search), run from the repo root:
    from training.train import TrainConfig, train
    result = train(TrainConfig(data_root="data/processed", lr=3e-4, batch_size=16))
    print(result["best_val_miou"])

Outputs in out_dir (default runs/unet_lr{lr}_bs{bs}/):
    best_model.pth   weights with the highest validation mIoU (+ config, epoch, score)
    last_model.pth   weights after the final epoch
    history.csv / history.json   per-epoch train loss, val loss, val mIoU, val pixel accuracy, per-class IoU
"""
import argparse
import csv
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from models.unet import NUM_CLASSES, build_unet
from training.dataset import SegPatchDataset
from training.loss import CEDiceLoss

# Member 1's five-class mapping (ids 0..4, 255 = ignored)
DEFAULT_CLASS_NAMES = ["vegetation", "water", "roads", "buildings", "bare_soil"]


@dataclass
class TrainConfig:
    member1_dir: str = ""            # Member1_Final_Handover folder: uses her LoveDADataset + clean manifest
    data_root: str = "data/processed"  # used only when member1_dir is empty
    out_dir: str = ""                # empty -> runs/unet_lr{lr}_bs{batch_size}
    num_classes: int = NUM_CLASSES
    class_names: list = field(default_factory=lambda: list(DEFAULT_CLASS_NAMES))
    epochs: int = 50
    batch_size: int = 8
    lr: float = 1e-4
    weight_decay: float = 0.0
    ce_weight: float = 1.0
    dice_weight: float = 1.0
    ignore_index: int = 255
    pretrained: bool = True
    normalize: bool = True           # set False if Member 1 already saved normalised arrays
    augment: bool = True             # online flips/rotations on the training split
    num_workers: int = 2
    patience: int = 10               # early stop after this many epochs without val mIoU gain (0 = off)
    seed: int = 42
    device: str = ""                 # empty -> cuda if available
    max_batches: int = 0             # >0 limits batches per epoch (quick smoke tests)
    
    
    resume: bool = False
    amp: bool = True          # continue from out_dir/last_model.pth if it exists


def confusion_matrix(pred: torch.Tensor, target: torch.Tensor, num_classes: int, ignore_index: int) -> torch.Tensor:
    valid = target != ignore_index
    idx = target[valid] * num_classes + pred[valid]
    return torch.bincount(idx, minlength=num_classes ** 2).reshape(num_classes, num_classes)


def scores_from_cm(cm: np.ndarray) -> dict:
    tp = np.diag(cm).astype(np.float64)
    denom = cm.sum(0) + cm.sum(1) - tp
    iou = np.where(denom > 0, tp / np.maximum(denom, 1), np.nan)
    return {
        "miou": float(np.nanmean(iou)),
        "pixel_acc": float(tp.sum() / max(cm.sum(), 1)),
        "per_class_iou": [None if np.isnan(v) else float(v) for v in iou],
    }


def run_epoch(model, loader, criterion, device, cfg, optimizer=None, scaler=None):
    training = optimizer is not None
    model.train(training)
    total_loss, n = 0.0, 0
    cm = torch.zeros(cfg.num_classes, cfg.num_classes, dtype=torch.long, device=device)
    use_amp = cfg.amp and device.type == "cuda"
    with torch.set_grad_enabled(training):
        for i, (imgs, masks) in enumerate(loader):
            if cfg.max_batches and i >= cfg.max_batches:
                break
            imgs, masks = imgs.to(device, non_blocking=True), masks.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits = model(imgs)
                loss = criterion(logits, masks)
            if training:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                cm += confusion_matrix(logits.argmax(1), masks, cfg.num_classes, cfg.ignore_index)
            total_loss += loss.item() * imgs.size(0)
            n += imgs.size(0)
    out = {"loss": total_loss / max(n, 1)}
    if not training:
        out.update(scores_from_cm(cm.cpu().numpy()))
    return out


def make_datasets(cfg: TrainConfig):
    """Member 1's loader (clean manifest, her normalisation + augmentation) or the plain folder loader."""
    if cfg.member1_dir:
        import sys
        root = Path(cfg.member1_dir).resolve()
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))  # DataLoader workers on Windows inherit sys.path
        import dataset_loader as m1
        manifest = root / "dataset" / "clean_patch_manifest.csv"
        return (m1.LoveDADataset("train", manifest_path=manifest, project_path=root, seed=cfg.seed),
                m1.LoveDADataset("val", manifest_path=manifest, project_path=root, seed=cfg.seed))
    return (SegPatchDataset(cfg.data_root, "train", normalize=cfg.normalize, augment=cfg.augment),
            SegPatchDataset(cfg.data_root, "val", normalize=cfg.normalize, augment=False))


def train(cfg: TrainConfig) -> dict:
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = torch.device(cfg.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    out_dir = Path(cfg.out_dir or f"runs/unet_lr{cfg.lr:g}_bs{cfg.batch_size}")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2))

    train_ds, val_ds = make_datasets(cfg)
    pin = device.type == "cuda"
    train_dl = DataLoader(train_ds, cfg.batch_size, shuffle=True, num_workers=cfg.num_workers,
                          pin_memory=pin, drop_last=len(train_ds) > cfg.batch_size)
    val_dl = DataLoader(val_ds, cfg.batch_size, shuffle=False, num_workers=cfg.num_workers, pin_memory=pin)

    model = build_unet(cfg.num_classes, cfg.pretrained).to(device)
    criterion = CEDiceLoss(cfg.ce_weight, cfg.dice_weight, cfg.ignore_index)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)
    scaler = torch.amp.GradScaler(
        device.type, enabled=cfg.amp and device.type == "cuda"
    )

    print(f"Device: {device} | train patches: {len(train_ds)} | val patches: {len(val_ds)}")
    history, best_miou, best_epoch, stale, start = [], -1.0, 0, 0, 1
    last_path = out_dir / "last_model.pth"
    if cfg.resume and last_path.exists():  # continue an interrupted run from its last finished epoch
        ck = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model_state"])
        optimizer.load_state_dict(ck["optimizer_state"])
        scheduler.load_state_dict(ck["scheduler_state"])
        scaler.load_state_dict(ck["scaler_state"])
        history, best_miou, best_epoch, stale = ck["history"], ck["best_miou"], ck["best_epoch"], ck["stale"]
        start = ck["epoch"] + 1
        print(f"Resuming from epoch {start} (best val mIoU so far {best_miou:.4f})")
    for epoch in range(start, cfg.epochs + 1):
        t0 = time.time()
        tr = run_epoch(model, train_dl, criterion, device, cfg, optimizer, scaler)
        va = run_epoch(model, val_dl, criterion, device, cfg)
        scheduler.step(va["miou"])
        row = {
            "epoch": epoch,
            "lr": optimizer.param_groups[0]["lr"],
            "train_loss": tr["loss"],
            "val_loss": va["loss"],
            "val_miou": va["miou"],
            "val_pixel_acc": va["pixel_acc"],
            **{f"iou_{name}": v for name, v in zip(cfg.class_names, va["per_class_iou"])},
            "seconds": round(time.time() - t0, 1),
        }
        history.append(row)
        print(f"Epoch {epoch:3d} | train loss {tr['loss']:.4f} | val loss {va['loss']:.4f} "
              f"| val mIoU {va['miou']:.4f} | val acc {va['pixel_acc']:.4f} | {row['seconds']}s")

        ckpt = {"model_state": model.state_dict(), "epoch": epoch, "val_miou": va["miou"], "config": asdict(cfg)}
        if va["miou"] > best_miou:
            best_miou, best_epoch, stale = va["miou"], epoch, 0
            torch.save(ckpt, out_dir / "best_model.pth")
        else:
            stale += 1
        torch.save({**ckpt, "optimizer_state": optimizer.state_dict(), "scheduler_state": scheduler.state_dict(),
                    "scaler_state": scaler.state_dict(), "history": history, "best_miou": best_miou,
                    "best_epoch": best_epoch, "stale": stale}, last_path)
        _save_history(history, out_dir)
        if cfg.patience and stale >= cfg.patience:
            print(f"Early stopping: no val mIoU gain for {cfg.patience} epochs.")
            break

    print(f"Best val mIoU {best_miou:.4f} at epoch {best_epoch}. Saved to {out_dir}")
    return {"best_val_miou": best_miou, "best_epoch": best_epoch, "out_dir": str(out_dir), "history": history}


def _save_history(history: list, out_dir: Path) -> None:
    (out_dir / "history.json").write_text(json.dumps(history, indent=2))
    with open(out_dir / "history.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)


def parse_args() -> TrainConfig:
    cfg = TrainConfig()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name, value in asdict(cfg).items():
        flag = "--" + name.replace("_", "-")
        if isinstance(value, bool):
            p.add_argument(flag, type=lambda s: s.lower() in ("1", "true", "yes"), default=value)
        elif isinstance(value, list):
            p.add_argument(flag, nargs="+", default=value)
        else:
            p.add_argument(flag, type=type(value), default=value)
    return TrainConfig(**vars(p.parse_args()))


if __name__ == "__main__":
    train(parse_args())
