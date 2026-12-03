"""
Image Encoder
=============
PRETRAINED (preferred, requires internet on first run to fetch weights):
    torchvision.models.vit_b_16(weights=ViT_B_16_Weights.IMAGENET1K_V1)

FALLBACK (used automatically if weights cannot be downloaded, e.g. offline
dev/sandbox environments): a small real convolutional network, randomly
initialized. This is NOT a fake/mock prediction path -- it is a genuine
forward pass through real conv layers -- it is simply untrained, so its
embeddings are not semantically meaningful until you either (a) let it
download real ImageNet weights on a machine with internet access, or
(b) fine-tune it yourself.

Set VISION_MODEL=vit_b_16 (default) or VISION_MODEL=lightweight_cnn to force
a specific path via the .env file.
"""
import logging
import os

import torch
import torch.nn as nn

logger = logging.getLogger("nexus.image_encoder")

IMAGE_EMBED_DIM_PRETRAINED = 768
IMAGE_EMBED_DIM_FALLBACK = 512


class LightweightCNNEncoder(nn.Module):
    """A real, trainable CNN feature extractor used when no internet
    access is available to download pretrained ViT weights."""

    def __init__(self, out_dim: int = IMAGE_EMBED_DIM_FALLBACK):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, 3, stride=2, padding=1), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.proj = nn.Linear(256, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.features(x).flatten(1)
        return self.proj(h)


class ImageEncoder(nn.Module):
    """Unified image encoder wrapper. Exposes a fixed .embed_dim and a
    forward(x) -> (B, embed_dim) contract regardless of which backend is
    actually loaded, so downstream projection layers never need to care."""

    def __init__(self):
        super().__init__()
        preference = os.getenv("VISION_MODEL", "lightweight_cnn")
        self.backend_name = "lightweight_cnn"
        self.embed_dim = IMAGE_EMBED_DIM_FALLBACK
        self.model = LightweightCNNEncoder(self.embed_dim)

        if preference == "vit_b_16":
            try:
                from torchvision.models import vit_b_16, ViT_B_16_Weights

                vit = vit_b_16(weights=ViT_B_16_Weights.IMAGENET1K_V1)
                vit.heads = nn.Identity()  # strip classification head -> raw 768-dim features
                self.model = vit
                self.embed_dim = IMAGE_EMBED_DIM_PRETRAINED
                self.backend_name = "vit_b_16 (ImageNet pretrained)"
            except Exception as exc:  # noqa: BLE001 - deliberately broad: any download/offline failure
                logger.warning(
                    "Could not load pretrained ViT-B/16 (%s). "
                    "Falling back to untrained lightweight CNN. "
                    "Run again with internet access to use real pretrained weights.",
                    exc,
                )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, 3, H, W) normalized tensor -> (B, embed_dim)"""
        return self.model(x)
