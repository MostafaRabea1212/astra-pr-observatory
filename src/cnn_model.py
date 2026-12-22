"""
Ultra-simple 3-layer Scratch PyTorch CNN + Raw-Pixel K-Means helper for real DESI DR10 cutouts.
Zero pretrained weights. Zero OpenCV handcrafted feature extraction.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

IMAGE_CLASSES = ["GALAXY", "QSO", "STAR"]
CNN_IMAGE_SIZE = 64
KMEANS_IMAGE_SIZE = 32


class SkyPatchCNN(nn.Module):
    """Textbook 3-layer CNN trained 100% from scratch (no pretrained weights)."""

    def __init__(self, num_classes: int = 3) -> None:
        super().__init__()
        self.conv_layers = nn.Sequential(
            # Layer 1: 64x64x3 -> 32x32x16
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # Layer 2: 32x32x16 -> 16x16x32
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # Layer 3: 16x16x32 -> 8x8x64
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 8 * 8, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv_layers(x)
        return self.fc(x)


def image_to_cnn_tensor(pil_image: Image.Image) -> torch.Tensor:
    """Resize RGB image to 64x64, scale pixels to [0, 1], and convert to tensor (1, 3, 64, 64)."""
    img = pil_image.convert("RGB").resize((CNN_IMAGE_SIZE, CNN_IMAGE_SIZE))
    arr = np.asarray(img, dtype=np.float32) / 255.0
    chw = np.transpose(arr, (2, 0, 1))
    return torch.from_numpy(chw).unsqueeze(0)


def image_to_flat_pixels(pil_image: Image.Image) -> np.ndarray:
    """Resize RGB image to 32x32, scale pixels to [0, 1], and flatten to 1D vector for K-Means."""
    img = pil_image.convert("RGB").resize((KMEANS_IMAGE_SIZE, KMEANS_IMAGE_SIZE))
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return arr.flatten().reshape(1, -1)


def load_cnn_model(weights_path: Path) -> SkyPatchCNN:
    """Load saved scratch-trained SkyPatchCNN weights for instant inference."""
    model = SkyPatchCNN(num_classes=len(IMAGE_CLASSES))
    state = torch.load(weights_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model


def predict_cnn(pil_image: Image.Image, model: SkyPatchCNN) -> tuple[str, np.ndarray]:
    """Predict celestial class and class probabilities from a telescope image."""
    tensor = image_to_cnn_tensor(pil_image)
    with torch.no_grad():
        logits = model(tensor)
        probs = F.softmax(logits, dim=1).numpy()[0]
    pred_class = IMAGE_CLASSES[int(np.argmax(probs))]
    return pred_class, probs
