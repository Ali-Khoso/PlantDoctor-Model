"""MobileNetV3-Large, fine-tuned from ImageNet weights.

Chosen for the phone: about 4.2 M parameters (about 8.5 MB at 16-bit), runs in a few
milliseconds on the Neural Engine, and fine-tunes well on PlantVillage.
"""

from __future__ import annotations

import torch
from torch import nn
from torchvision.models import MobileNet_V3_Large_Weights, mobilenet_v3_large

from . import config


class Normalize(nn.Module):
    """Turns 0–1 RGB pixels into ImageNet-normalized input, inside the model."""

    def __init__(self, mean=config.MEAN, std=config.STD) -> None:
        super().__init__()
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / self.std


def build_model(num_classes: int = config.NUM_CLASSES, pretrained: bool = True) -> nn.Sequential:
    weights = MobileNet_V3_Large_Weights.IMAGENET1K_V2 if pretrained else None
    backbone = mobilenet_v3_large(weights=weights)
    head = backbone.classifier[-1]
    backbone.classifier[-1] = nn.Linear(head.in_features, num_classes)
    return nn.Sequential(Normalize(), backbone)


class ProbabilityModel(nn.Module):
    """What ships: 0–1 pixels in, calibrated class probabilities out."""

    def __init__(self, model: nn.Module, temperature: float = 1.0) -> None:
        super().__init__()
        self.model = model
        self.register_buffer("temperature", torch.tensor(float(temperature)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.model(x) / self.temperature, dim=1)


def pick_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_checkpoint(path, device: torch.device | str = "cpu") -> tuple[nn.Sequential, dict]:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model = build_model(len(checkpoint["labels"]), pretrained=False)
    model.load_state_dict(checkpoint["model"])
    return model.to(device).eval(), checkpoint
