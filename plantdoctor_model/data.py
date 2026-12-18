"""Dataset and image transforms.

Evaluation preprocessing mirrors what the app does with Vision's `.centerCrop`: scale the
shorter side to 224, then take the centered 224 x 224 square. Normalization is not here; it
lives inside the model so the Core ML file gets it for free.
"""

from __future__ import annotations

from pathlib import Path

import torch
from PIL import Image as PILImage
from torch.utils.data import Dataset
from torchvision import transforms as T

from . import config
from .splits import Image


def train_transform(size: int = config.IMAGE_SIZE) -> T.Compose:
    # Lab photos are clean and centered. These augmentations push toward phone photos:
    # partial leaves, odd framing, any orientation, uneven light, slight blur.
    return T.Compose([
        T.RandomResizedCrop(size, scale=(0.45, 1.0), ratio=(0.8, 1.25)),
        T.RandomHorizontalFlip(),
        T.RandomVerticalFlip(),
        T.ColorJitter(brightness=0.35, contrast=0.35, saturation=0.25, hue=0.03),
        T.RandomApply([T.GaussianBlur(kernel_size=5, sigma=(0.1, 1.5))], p=0.2),
        T.ToTensor(),
    ])


def eval_transform(size: int = config.IMAGE_SIZE) -> T.Compose:
    return T.Compose([T.Resize(size), T.CenterCrop(size), T.ToTensor()])


class LeafDataset(Dataset):
    def __init__(self, images: list[Image], labels: list[str], root: Path, transform) -> None:
        index = {label: i for i, label in enumerate(labels)}
        self.items = [(root / image.path, index[image.label]) for image in images]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int]:
        path, target = self.items[i]
        with PILImage.open(path) as image:
            return self.transform(image.convert("RGB")), target
