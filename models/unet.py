"""U-Net with a pretrained ResNet-34 encoder.

Member 2: Syafiq - Main AI model (U-Net with ResNet-34)

Classes (Member 1's mapping): 0 vegetation, 1 water, 2 roads, 3 buildings, 4 bare soil.

    from models.unet import load_unet, predict_mask
    model = load_unet("runs/unet_lr0.0001_bs8/best_model.pth")
    mask = predict_mask(model, pil_image)   # (H, W) numpy array of class ids 0..4
"""
import numpy as np
import segmentation_models_pytorch as smp
import torch
import torch.nn.functional as F
from PIL import Image

NUM_CLASSES = 5
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def build_unet(num_classes: int = NUM_CLASSES, pretrained: bool = True) -> torch.nn.Module:
    """U-Net whose encoder is ResNet-34 pretrained on ImageNet.

    Outputs raw logits of shape (B, num_classes, H, W). H and W must be divisible by 32
    (512 x 512 patches are fine).
    """
    return smp.Unet(
        encoder_name="resnet34",
        encoder_weights="imagenet" if pretrained else None,
        in_channels=3,
        classes=num_classes,
    )


def load_unet(weights_path: str, num_classes: int = NUM_CLASSES, device: str = "cpu") -> torch.nn.Module:
    """Load a trained model for inference (dashboard / evaluation)."""
    model = build_unet(num_classes, pretrained=False)
    ckpt = torch.load(weights_path, map_location=device)
    state = ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt
    model.load_state_dict(state)
    return model.to(device).eval()


@torch.no_grad()
def predict_mask(model: torch.nn.Module, image: Image.Image) -> np.ndarray:
    """Segment one RGB image of any size; returns an (H, W) uint8 map of class ids."""
    device = next(model.parameters()).device
    img = np.array(image.convert("RGB"), dtype=np.float32) / 255.0
    img = (img - IMAGENET_MEAN) / IMAGENET_STD
    x = torch.from_numpy(img.transpose(2, 0, 1)).unsqueeze(0).to(device)
    h, w = x.shape[-2:]
    pad_h, pad_w = (32 - h % 32) % 32, (32 - w % 32) % 32  # U-Net needs sizes divisible by 32
    x = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")
    logits = model(x)[..., :h, :w]
    return logits.argmax(1)[0].cpu().numpy().astype(np.uint8)
