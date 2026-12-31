from pathlib import Path
import json
import numpy as np
import torch
from PIL import Image

from training.train import TrainConfig, make_datasets
from models.unet import build_unet
from utils.coverage import calculate_coverage
from utils.segmentation import colorize_mask

# Load validation dataset
dataset_path = Path.home() / "Documents/Member1_Final_Handover"
cfg = TrainConfig(member1_dir=str(dataset_path))
_, val_dataset = make_datasets(cfg)

# Find suitable urban image
for i in range(len(val_dataset)):
    image, ground_truth = val_dataset[i]

    mask = ground_truth.numpy()
    valid_pixels = np.count_nonzero(mask != 255)

    if valid_pixels / mask.size < 0.80:
        continue

    roads = np.count_nonzero(mask == 2) / valid_pixels
    buildings = np.count_nonzero(mask == 3) / valid_pixels

    if roads >= 0.05 and buildings >= 0.10:
        print("Selected urban image:", i)
        print("Valid pixels:", valid_pixels / mask.size * 100, "%")
        break
else:
    raise RuntimeError("No suitable urban image found.")

# Load optimised model
model = build_unet(5, False)

checkpoint = torch.load(
    "runs/final_unet_resnet34/best_model.pth",
    map_location="cpu",
    weights_only=True
)

model.load_state_dict(checkpoint["model_state"])
model.eval()

# Generate prediction
with torch.inference_mode():
    logits = model(image.unsqueeze(0))
    prediction = logits.argmax(dim=1)[0].numpy()

# Restore original image colours
mean = np.array([0.485, 0.456, 0.406])
std = np.array([0.229, 0.224, 0.225])

original = image.permute(1, 2, 0).numpy()
original = np.clip(original * std + mean, 0, 1)
original = (original * 255).astype(np.uint8)

# Create output folder
output = Path("results/final_model/urban_demo_clean")
output.mkdir(parents=True, exist_ok=True)

# Save images
Image.fromarray(original).save(output / "original.png")

Image.fromarray(
    colorize_mask(ground_truth.numpy())
).save(output / "ground_truth.png")

Image.fromarray(
    colorize_mask(prediction)
).save(output / "prediction.png")

# Calculate coverage
coverage = calculate_coverage(prediction)

(output / "coverage.json").write_text(
    json.dumps(coverage, indent=4)
)

print(json.dumps(coverage, indent=4))
print("Output saved to:", output)