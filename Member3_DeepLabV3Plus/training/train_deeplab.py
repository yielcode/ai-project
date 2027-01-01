"""
Train DeepLabV3+ with ResNet-34.
Member 3: Kuggan

Supports automatic resume from the latest completed epoch.
"""

import sys
import json
import csv
import time
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from models.deeplabv3plus import (
    build_deeplabv3plus,
    NUM_CLASSES,
    CLASS_NAMES,
)
from training.loss import CEDiceLoss


# ==========================================
# CONFIGURATION
# ==========================================

SEED = 42
EPOCHS = 50
BATCH_SIZE = 4
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 0.0
PATIENCE = 10
IGNORE_INDEX = 255

MEMBER1_DIR = Path(
    "/content/Member1_Original_Recovery/"
    "Member1_Final_Handover"
)

OUTPUT_DIR = (
    Path(__file__).resolve().parent.parent
    / "runs" / "deeplabv3plus"
)

CHECKPOINT_PATH = OUTPUT_DIR / "last_model.pth"
BEST_MODEL_PATH = OUTPUT_DIR / "best_model.pth"
NUM_WORKERS = 0


# ==========================================
# REPRODUCIBILITY
# ==========================================

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_rng_state():
    state = {
        "python_rng_state": random.getstate(),
        "numpy_rng_state": np.random.get_state(),
        "torch_rng_state": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda_rng_state"] = torch.cuda.get_rng_state_all()
    return state


def load_rng_state(state):
    if not state:
        return
    random.setstate(state["python_rng_state"])
    np.random.set_state(state["numpy_rng_state"])
    torch.set_rng_state(state["torch_rng_state"])
    if torch.cuda.is_available() and "cuda_rng_state" in state:
        torch.cuda.set_rng_state_all(state["cuda_rng_state"])


# ==========================================
# CONFUSION MATRIX AND METRICS
# ==========================================

def confusion_matrix(pred, target):
    valid = target != IGNORE_INDEX
    target = target[valid]
    pred = pred[valid]

    indices = target * NUM_CLASSES + pred

    return torch.bincount(
        indices,
        minlength=NUM_CLASSES ** 2
    ).reshape(NUM_CLASSES, NUM_CLASSES)


def calculate_metrics(cm):
    cm = cm.astype(np.float64)
    tp = np.diag(cm)

    denominator = cm.sum(axis=0) + cm.sum(axis=1) - tp

    iou = np.divide(
        tp,
        denominator,
        out=np.full(NUM_CLASSES, np.nan),
        where=denominator > 0
    )

    precision = np.divide(
        tp,
        cm.sum(axis=0),
        out=np.full(NUM_CLASSES, np.nan),
        where=cm.sum(axis=0) > 0
    )

    recall = np.divide(
        tp,
        cm.sum(axis=1),
        out=np.full(NUM_CLASSES, np.nan),
        where=cm.sum(axis=1) > 0
    )

    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.full(NUM_CLASSES, np.nan),
        where=(precision + recall) > 0
    )

    accuracy = tp.sum() / max(cm.sum(), 1)

    return {
        "miou": float(np.nanmean(iou)),
        "accuracy": float(accuracy),
        "precision": float(np.nanmean(precision)),
        "recall": float(np.nanmean(recall)),
        "f1": float(np.nanmean(f1)),
        "per_class_iou": [
            None if np.isnan(v) else float(v)
            for v in iou
        ],
    }


# ==========================================
# DATASET LOADING
# ==========================================

def make_datasets():
    member1_path = str(MEMBER1_DIR.resolve())

    if not MEMBER1_DIR.exists():
        raise FileNotFoundError(
            f"Original Member 1 handover not found: {MEMBER1_DIR}"
        )

    if member1_path not in sys.path:
        sys.path.insert(0, member1_path)

    import dataset_loader as m1

    # Guard against accidentally importing a different dataset_loader.
    loaded_path = Path(m1.__file__).resolve()
    expected_path = (MEMBER1_DIR / "dataset_loader.py").resolve()
    if loaded_path != expected_path:
        raise ImportError(
            f"Wrong dataset_loader imported: {loaded_path}. "
            f"Expected: {expected_path}"
        )

    manifest = MEMBER1_DIR / "dataset" / "clean_patch_manifest.csv"

    train_ds = m1.LoveDADataset(
        split="train",
        manifest_path=manifest,
        project_path=MEMBER1_DIR,
        seed=SEED
    )

    val_ds = m1.LoveDADataset(
        split="val",
        manifest_path=manifest,
        project_path=MEMBER1_DIR,
        seed=SEED
    )

    return train_ds, val_ds


# ==========================================
# TRAINING / VALIDATION EPOCH
# ==========================================

def run_epoch(model, loader, criterion, optimizer, scaler, device):
    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    total_samples = 0

    cm = torch.zeros(
        NUM_CLASSES,
        NUM_CLASSES,
        dtype=torch.long,
        device=device
    )

    for images, masks in loader:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            with torch.autocast(
                device_type=device.type,
                enabled=(device.type == "cuda")
            ):
                logits = model(images)
                loss = criterion(logits, masks)

            if training:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

        total_loss += loss.item() * images.size(0)
        total_samples += images.size(0)

        if not training:
            cm += confusion_matrix(
                logits.argmax(dim=1),
                masks
            )

    average_loss = total_loss / max(total_samples, 1)

    if training:
        return {"loss": average_loss}

    metrics = calculate_metrics(cm.cpu().numpy())

    return {
        "loss": average_loss,
        **metrics
    }


# ==========================================
# SAVE TRAINING HISTORY
# ==========================================

def save_history(history):
    if not history:
        return

    with open(OUTPUT_DIR / "history.json", "w") as f:
        json.dump(history, f, indent=2)

    with open(OUTPUT_DIR / "history.csv", "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(history[0].keys())
        )
        writer.writeheader()
        writer.writerows(history)


def atomic_torch_save(data, destination):
    """Write to a temporary file first, then replace the checkpoint."""
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    torch.save(data, temporary)
    temporary.replace(destination)


# ==========================================
# MAIN TRAINING FUNCTION
# ==========================================

def train(resume=True):
    set_seed(SEED)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print("Device:", device)

    train_ds, val_ds = make_datasets()
    print("Training patches:", len(train_ds))
    print("Validation patches:", len(val_ds))

    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=(device.type == "cuda"),
        drop_last=len(train_ds) > BATCH_SIZE
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(device.type == "cuda")
    )

    model = build_deeplabv3plus(
        num_classes=NUM_CLASSES,
        pretrained=True
    ).to(device)

    criterion = CEDiceLoss(
        ce_weight=1.0,
        dice_weight=1.0,
        ignore_index=IGNORE_INDEX
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=3
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=(device.type == "cuda")
    )

    config = {
        "architecture": "DeepLabV3+",
        "encoder": "ResNet-34",
        "pretrained": "ImageNet",
        "num_classes": NUM_CLASSES,
        "class_names": CLASS_NAMES,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "optimizer": "Adam",
        "loss": "CrossEntropy + Dice",
        "ignore_index": IGNORE_INDEX,
        "early_stopping_patience": PATIENCE,
        "seed": SEED
    }

    with open(OUTPUT_DIR / "config.json", "w") as f:
        json.dump(config, f, indent=4)

    history = []
    best_miou = -1.0
    best_epoch = 0
    stale = 0
    start_epoch = 1

    # ======================================
    # RESUME FROM LAST CHECKPOINT
    # ======================================

    if resume and CHECKPOINT_PATH.exists():
        print("\nCheckpoint found. Loading saved training progress...")

        checkpoint = torch.load(
            CHECKPOINT_PATH,
            map_location=device,
            weights_only=False
        )

        required_keys = [
            "model_state",
            "optimizer_state",
            "scheduler_state",
            "scaler_state",
            "epoch",
            "history",
            "best_miou",
            "best_epoch",
            "stale",
        ]

        missing = [key for key in required_keys if key not in checkpoint]
        if missing:
            raise RuntimeError(
                "Checkpoint is missing resume information: "
                + ", ".join(missing)
                + ". It may have been created by the older script. "
                  "Do not delete it; inspect it before deciding how to proceed."
            )

        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        scheduler.load_state_dict(checkpoint["scheduler_state"])
        scaler.load_state_dict(checkpoint["scaler_state"])

        history = checkpoint["history"]
        best_miou = checkpoint["best_miou"]
        best_epoch = checkpoint["best_epoch"]
        stale = checkpoint["stale"]
        start_epoch = checkpoint["epoch"] + 1

        load_rng_state(checkpoint.get("rng_state"))

        print("Resuming after epoch:", checkpoint["epoch"])
        print("Next epoch:", start_epoch)
        print("Best epoch so far:", best_epoch)
        print("Best validation mIoU:", round(best_miou, 4))
        print("Early-stopping counter:", stale)

    elif resume:
        print("\nNo previous checkpoint found. Starting from Epoch 1.")
    else:
        print("\nResume disabled. Starting a fresh training run.")

    if start_epoch > EPOCHS:
        print("Training has already reached the configured epoch limit.")
        return history

    if stale >= PATIENCE:
        print("The saved checkpoint had already reached early stopping.")
        return history

    print("\nStarting DeepLabV3+ training...")
    print("Maximum epochs:", EPOCHS)
    print("Batch size:", BATCH_SIZE)

    # ======================================
    # EPOCH LOOP
    # ======================================

    for epoch in range(start_epoch, EPOCHS + 1):
        start_time = time.time()

        train_result = run_epoch(
            model, train_loader, criterion,
            optimizer, scaler, device
        )

        val_result = run_epoch(
            model, val_loader, criterion,
            None, scaler, device
        )

        scheduler.step(val_result["miou"])

        elapsed = round(time.time() - start_time, 1)

        row = {
            "epoch": epoch,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "train_loss": train_result["loss"],
            "val_loss": val_result["loss"],
            "val_miou": val_result["miou"],
            "val_accuracy": val_result["accuracy"],
            "val_precision": val_result["precision"],
            "val_recall": val_result["recall"],
            "val_f1": val_result["f1"],
            "seconds": elapsed
        }

        for name, value in zip(
            CLASS_NAMES,
            val_result["per_class_iou"]
        ):
            row[f"iou_{name}"] = value

        history.append(row)

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"Train Loss: {train_result['loss']:.4f} | "
            f"Val Loss: {val_result['loss']:.4f} | "
            f"Val mIoU: {val_result['miou']:.4f} | "
            f"Val Accuracy: {val_result['accuracy']:.4f} | "
            f"Time: {elapsed}s"
        )

        # Update best model and early-stopping counter.
        if val_result["miou"] > best_miou:
            best_miou = val_result["miou"]
            best_epoch = epoch
            stale = 0

            best_checkpoint = {
                "model_state": model.state_dict(),
                "epoch": epoch,
                "val_miou": val_result["miou"],
                "config": config
            }
            atomic_torch_save(best_checkpoint, BEST_MODEL_PATH)
            print("  Best model checkpoint saved.")
        else:
            stale += 1

        # Save complete latest state after every completed epoch.
        latest_checkpoint = {
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "scaler_state": scaler.state_dict(),
            "epoch": epoch,
            "val_miou": val_result["miou"],
            "config": config,
            "history": history,
            "best_miou": best_miou,
            "best_epoch": best_epoch,
            "stale": stale,
            "rng_state": save_rng_state(),
        }

        atomic_torch_save(latest_checkpoint, CHECKPOINT_PATH)
        save_history(history)

        print(f"  Latest checkpoint saved (completed epoch {epoch}).")

        if stale >= PATIENCE:
            print(
                f"\nEarly stopping: "
                f"No improvement for {PATIENCE} epochs."
            )
            break

    print("\nTraining session finished.")
    print("Best epoch:", best_epoch)
    print("Best validation mIoU:", round(best_miou, 4))
    print("Results saved to:", OUTPUT_DIR)

    return history


if __name__ == "__main__":
    train(resume=True)
