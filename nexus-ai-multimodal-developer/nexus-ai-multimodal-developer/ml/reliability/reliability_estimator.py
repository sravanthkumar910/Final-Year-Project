"""
Modality Reliability Estimator (proposed NEXUS component)
===========================================================
A trainable gated MLP that maps (projected embedding + quality metrics)
to a scalar reliability score in [0, 1] per modality. Differentiable end
to end so it can be trained jointly with the rest of the network, or
pretrained separately on quality-labeled data.
"""
import torch
import torch.nn as nn

NUM_QUALITY_METRICS = 4  # e.g. [sharpness/snr, resolution/duration, confidence, corruption]


class ReliabilityEstimator(nn.Module):
    def __init__(self, embed_dim: int, quality_dim: int = NUM_QUALITY_METRICS, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_dim + quality_dim, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(inplace=True),
            nn.Linear(hidden // 2, 1),
            nn.Sigmoid(),
        )

    def forward(self, embedding: torch.Tensor, quality_metrics: torch.Tensor) -> torch.Tensor:
        """embedding: (B, embed_dim), quality_metrics: (B, quality_dim) -> (B, 1) in [0,1]"""
        x = torch.cat([embedding, quality_metrics], dim=-1)
        return self.net(x)


class MultimodalReliabilityEstimator(nn.Module):
    """One ReliabilityEstimator per modality, sharing the projected embed_dim."""

    def __init__(self, modalities: list, embed_dim: int):
        super().__init__()
        self.estimators = nn.ModuleDict({
            m: ReliabilityEstimator(embed_dim) for m in modalities
        })

    def forward(self, projected: dict, quality_metrics: dict) -> dict:
        """projected: {mod: (B, embed_dim)}, quality_metrics: {mod: (B, 4)}
        (only for AVAILABLE modalities) -> {mod: (B, 1)} reliability scores."""
        scores = {}
        for mod, emb in projected.items():
            q = quality_metrics.get(mod)
            if q is None:
                q = torch.full((emb.size(0), NUM_QUALITY_METRICS), 0.5, device=emb.device)
            scores[mod] = self.estimators[mod](emb, q)
        return scores
