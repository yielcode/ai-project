from pathlib import Path
import json
import numpy as np
import torch
from PIL import Image

from training.train import TrainConfig, make_datasets
from models.unet import build_unet
from utils.coverage import calculate_coverage
from utils.segmentation import colorize_mask

dataset_path = Path.home() / "Documents/Member1_Final_Handover"
cfg = TrainConfig(member1_dir=str(dataset_path))
_, val_dataset = make_datasets(cfg)

# Load Member 2's final model
checkpoint = torch.load(
    "results/unet_resnet34/best_model.pth",
    map_location="cpu",
    weights_only=True
)

model = build_unet(5, False)
model.load_state_dict(checkpoint["model_state"])
model.eval()

print("Model epoch:", checkpoint["epoch"])
print("Model mIoU:", checkpoint["val_miou"])

mean = np.array([0.485, 0.456, 0.406])
std = np.array([0.229, 0.224, 0.225])


def generate_demo(index, name):
    image, ground_truth = val_dataset[index]

    with torch.inference_mode():
        logits = model(image.unsqueeze(0))
        prediction = logits.argmax(dim=1)[0].numpy()

    original = image.permute(1, 2, 0).numpy()
    original = np.clip(original * std + mean, 0, 1)
    original = (original * 255).astype(np.uint8)

    output = Path("results/final_model_bs4") / name
    output.mkdir(parents=True, exist_ok=True)

    Image.fromarray(original).save(output / "original.png")

    Image.fromarray(
        colorize_mask(ground_truth.numpy())
    ).save(output / "ground_truth.png")

    Image.fromarray(
        colorize_mask(prediction)
    ).save(output / "prediction.png")

    coverage = calculate_coverage(prediction)

    (output / "coverage.json").write_text(
        json.dumps(coverage, indent=4)
    )

    print(f"\n{name} - Image {index}")
    print(json.dumps(coverage, indent=4))
    print("Saved to:", output)


# Generate rural example
generate_demo(0, "rural")

# Find a well-labelled urban example
for i in range(len(val_dataset)):
    image, ground_truth = val_dataset[i]
    mask = ground_truth.numpy()

    valid = np.count_nonzero(mask != 255)

    if valid / mask.size < 0.80:
        continue

    roads = np.count_nonzero(mask == 2) / valid
    buildings = np.count_nonzero(mask == 3) / valid

    if roads >= 0.05 and buildings >= 0.10:
        generate_demo(i, "urban")
        break
else:
    raise RuntimeError("No suitable urban image found.")