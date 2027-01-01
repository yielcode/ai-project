from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
run = root / "runs/final_unet_resnet34"
output = root / "results/final_model"
output.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(output / "history.csv")
best = df.loc[df["val_miou"].idxmax()]

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

axes[0].plot(df["epoch"], df["train_loss"], label="Training Loss")
axes[0].plot(df["epoch"], df["val_loss"], label="Validation Loss")
axes[0].set_title("Training and Validation Loss")
axes[0].legend()

axes[1].plot(df["epoch"], df["val_miou"] * 100, marker="o")
axes[1].set_title("Validation mIoU")
axes[1].set_ylabel("mIoU (%)")

axes[2].plot(df["epoch"], df["val_pixel_acc"] * 100, marker="o")
axes[2].set_title("Validation Pixel Accuracy")
axes[2].set_ylabel("Accuracy (%)")

for ax in axes:
    ax.axvline(best["epoch"], color="green", linestyle="--")
    ax.set_xlabel("Epoch")
    ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(output / "final_training_performance.png", dpi=300)
plt.close()

print("Best epoch:", int(best["epoch"]))
print("Best mIoU:", best["val_miou"])
print("Best accuracy:", best["val_pixel_acc"])
print("Graphs saved to:", output)