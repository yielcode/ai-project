from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

LEARNING_RATES = [0.001, 0.0001, 0.00001]
EPOCHS = 10

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results" / "tuning_summary"
OUTPUT.mkdir(parents=True, exist_ok=True)

results = []

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

for lr in LEARNING_RATES:

    folders = [
        ROOT / base / "tuning_10epochs_fp32" / name
        for base in ["runs", "results"]
        for name in [f"lr_{lr:g}", f"lr_{lr:.5f}".rstrip("0")]
    ]

    history = next(
        (folder / "history.csv" for folder in folders
         if (folder / "history.csv").exists()),
        None
    )

    if history is None:
        print(f"LR {lr}: Results not available.")
        continue

    df = pd.read_csv(history)
    df = df[df["epoch"].between(1, EPOCHS)]
    df = df.drop_duplicates("epoch", keep="last")
    df = df.sort_values("epoch")

    metrics = [
        "train_loss", "val_loss",
        "val_miou", "val_pixel_acc"
    ]

    df = df.replace([float("inf"), -float("inf")], float("nan"))
    df = df.dropna(subset=metrics)

    if df.empty:
        continue

    best = df.loc[df["val_miou"].idxmax()]
    completed = set(df["epoch"]) == set(range(1, EPOCHS + 1))

    results.append({
        "learning_rate": lr,
        "batch_size": 1,
        "completed_epochs": len(df),
        "best_epoch": int(best["epoch"]),
        "best_val_miou": best["val_miou"],
        "val_accuracy_at_best_epoch": best["val_pixel_acc"],
        "training_minutes": df["seconds"].sum() / 60,
        "status": "Completed" if completed else "Incomplete"
    })

    label = f"LR {lr:g}"

    axes[0].plot(df["epoch"], df["train_loss"],
                 marker="o", label=label)

    axes[1].plot(df["epoch"], df["val_loss"],
                 marker="o", label=label)

    axes[2].plot(df["epoch"], df["val_miou"],
                 marker="o", label=label)

titles = [
    "Training Loss",
    "Validation Loss",
    "Validation mIoU"
]

for ax, title in zip(axes, titles):
    ax.set_title(title)
    ax.set_xlabel("Epoch")
    ax.grid(alpha=0.3)

    if ax.lines:
        ax.legend()

plt.tight_layout()
plt.savefig(OUTPUT / "training_comparison.png", dpi=300)
plt.close()

summary = pd.DataFrame(results)

if not summary.empty:
    summary.to_csv(OUTPUT / "tuning_results.csv", index=False)
    print(summary.to_string(index=False))

    if len(summary) == 3 and summary["status"].eq("Completed").all():
        best = summary.loc[summary["best_val_miou"].idxmax()]
        print("\nBest configuration:")
        print(best.to_string())
    else:
        print("\nWaiting for all three trials to finish.")

print(f"\nResults saved to: {OUTPUT}")