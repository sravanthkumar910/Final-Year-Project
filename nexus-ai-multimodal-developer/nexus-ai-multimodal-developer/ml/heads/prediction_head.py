"""
Prediction Head
================
Small MLP classifier on top of the unified multimodal representation.
Default task: binary/multi-class classification (configurable NUM_CLASSES).
Swap for a regression head (single linear output, no softmax) if your task
is regression -- see README Section "Changing the task".
"""
import torch
import torch.nn as nn


class PredictionHead(nn.Module):
    def __init__(self, embed_dim: int, num_classes: int = 2, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(embed_dim // 2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)  # raw logits; apply softmax/argmax outside
