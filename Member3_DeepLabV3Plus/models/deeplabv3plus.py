"""
DeepLabV3+ with ResNet-34 encoder.
Member 3: Kuggan
"""

import torch
import segmentation_models_pytorch as smp


NUM_CLASSES = 5

CLASS_NAMES = [
    "vegetation",
    "water",
    "roads",
    "buildings",
    "bare_soil"
]


def build_deeplabv3plus(num_classes=NUM_CLASSES, pretrained=True):

    model = smp.DeepLabV3Plus(
        encoder_name="resnet34",
        encoder_weights="imagenet" if pretrained else None,
        in_channels=3,
        classes=num_classes
    )

    return model


def load_deeplabv3plus(weights_path, device=None):

    if device is None:
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

    model = build_deeplabv3plus(
        num_classes=NUM_CLASSES,
        pretrained=False
    )

    checkpoint = torch.load(
        weights_path,
        map_location=device,
        weights_only=False
    )

    model.load_state_dict(checkpoint["model_state"])

    model = model.to(device)
    model.eval()

    return model


@torch.no_grad()
def predict_mask(model, image, device=None):

    if device is None:
        device = next(model.parameters()).device

    image = image.to(device)

    model.eval()

    output = model(image)

    predicted_mask = torch.argmax(output, dim=1)

    return predicted_mask
