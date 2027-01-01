from pathlib import Path
import torch
import numpy as np
from PIL import Image
from torchvision import transforms

from models.deeplabv3plus import (
    load_deeplabv3plus,
    CLASS_NAMES
)


# ImageNet normalisation used during model evaluation
IMAGE_TRANSFORM = transforms.Compose([
    transforms.Resize((512, 512)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


def load_model(weights_path, device=None):

    model = load_deeplabv3plus(
        weights_path=weights_path,
        device=device
    )

    return model


@torch.no_grad()
def predict_image(model, image, device=None):

    if device is None:
        device = next(model.parameters()).device

    # Accept a file path, PIL image, or RGB NumPy array
    if isinstance(image, (str, Path)):
        image = Image.open(image).convert("RGB")

    elif isinstance(image, np.ndarray):
        image = Image.fromarray(image).convert("RGB")

    else:
        image = image.convert("RGB")

    # Preprocess image
    input_tensor = IMAGE_TRANSFORM(image)
    input_tensor = input_tensor.unsqueeze(0).to(device)

    # Generate prediction
    predicted_mask = torch.argmax(
        model(input_tensor),
        dim=1
    )

    return predicted_mask.squeeze(0).cpu().numpy()
