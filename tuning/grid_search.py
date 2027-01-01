import argparse
import csv
import json
import math
from datetime import datetime
from pathlib import Path

import torch
from training.train import TrainConfig, train


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--member1-dir", required=True)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    dataset_path = Path(args.member1_dir).resolve()

    if not (dataset_path / "dataset_loader.py").exists():
        raise FileNotFoundError("Dataset loader not found")

    if not (dataset_path / "dataset/clean_patch_manifest.csv").exists():
        raise FileNotFoundError("Dataset manifest not found")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is not available")

    learning_rates = [0.001, 0.0001, 0.00001]
    epochs = 10
    batch_size = 1
    mode = "preliminary"

    if args.smoke_test:
        learning_rates = [0.0001]
        epochs = 1
        mode = "smoke_test"

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"{mode}_{timestamp}"

    results_dir = Path("results/tuning") / run_name
    results_dir.mkdir(parents=True, exist_ok=False)

    results = []

    for trial, lr in enumerate(learning_rates, start=1):

        print(f"\n===== Trial {trial} =====")
        print(f"Initial learning rate: {lr}")
        print(f"Batch size: {batch_size}")
        print("Precision: FP32")

        trial_dir = Path("runs/tuning") / run_name / f"lr_{lr:g}"

        config = TrainConfig(
            member1_dir=str(dataset_path),
            lr=lr,
            batch_size=batch_size,
            epochs=epochs,
            patience=10,
            ce_weight=1.0,
            dice_weight=1.0,
            seed=42,
            num_workers=0,
            pretrained=True,
            resume=False,
            device="cuda",
            amp=False,
            max_batches=2 if args.smoke_test else 0,
            out_dir=str(trial_dir)
        )

        train(config)

        with open(trial_dir / "history.csv", newline="") as f:
            history = list(csv.DictReader(f))

        if {int(row["epoch"]) for row in history} != set(
            range(1, epochs + 1)
        ):
            raise RuntimeError("Incomplete training history")

        for entry in history:
            for key in ["train_loss", "val_loss", "val_miou",
                        "val_pixel_acc"]:
                if not math.isfinite(float(entry[key])):
                    raise ValueError(f"Invalid metric: {key}")

        best = max(
            history,
            key=lambda row: float(row["val_miou"])
        )

        row = {
            "trial": trial,
            "learning_rate": lr,
            "batch_size": batch_size,
            "epochs": epochs,
            "precision": "FP32",
            "best_epoch": int(best["epoch"]),
            "best_val_miou": float(best["val_miou"]),
            "val_accuracy_at_best_epoch": float(best["val_pixel_acc"]),
            "training_minutes": sum(
                float(r["seconds"]) for r in history
            ) / 60,
            "checkpoint": str(trial_dir / "best_model.pth")
        }

        results.append(row)

        with open(
            results_dir / "tuning_results.csv",
            "w",
            newline=""
        ) as f:
            writer = csv.DictWriter(f, fieldnames=row.keys())
            writer.writeheader()
            writer.writerows(results)

        torch.cuda.empty_cache()

    if args.smoke_test:
        print("Smoke test completed.")
        return

    best = max(results, key=lambda x: x["best_val_miou"])

    with open(results_dir / "best_config.json", "w") as f:
        json.dump(best, f, indent=4)

    print("\n===== BEST CONFIGURATION =====")
    print(json.dumps(best, indent=4))


if __name__ == "__main__":
    main()