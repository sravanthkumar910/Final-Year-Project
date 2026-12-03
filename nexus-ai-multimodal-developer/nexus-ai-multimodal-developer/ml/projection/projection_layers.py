"""
Feature Projection
===================
Maps each modality's variable-dimension embedding into a shared
COMMON_EMBEDDING_DIM space so downstream fusion/attention/transformer
modules can treat all modalities uniformly.
"""
import os

import torch
import torch.nn as nn

COMMON_EMBEDDING_DIM = int(os.getenv("COMMON_EMBEDDING_DIM", "512"))


class ProjectionHead(nn.Module):
    """One learned projection per modality: Linear -> LayerNorm -> GELU -> Linear."""

    def __init__(self, in_dim: int, out_dim: int = COMMON_EMBEDDING_DIM, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(out_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MultimodalProjector(nn.Module):
    """Holds one ProjectionHead per modality, built from each encoder's embed_dim."""

    def __init__(self, modality_dims: dict, out_dim: int = COMMON_EMBEDDING_DIM):
        super().__init__()
        self.out_dim = out_dim
        self.heads = nn.ModuleDict({
            name: ProjectionHead(dim, out_dim) for name, dim in modality_dims.items()
        })

    def forward(self, embeddings: dict) -> dict:
        """embeddings: {modality_name: (B, in_dim)} for only the AVAILABLE modalities.
        Returns {modality_name: (B, out_dim)}."""
        return {name: self.heads[name](emb) for name, emb in embeddings.items()}
