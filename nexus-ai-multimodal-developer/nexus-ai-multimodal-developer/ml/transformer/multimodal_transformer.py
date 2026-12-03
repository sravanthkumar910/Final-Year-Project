"""
Multimodal Transformer (proposed NEXUS component)
====================================================
Takes the cross-attended modality tokens (+ the adaptively-fused vector as
an extra "summary" token) and reasons over them with a standard Transformer
encoder stack, then pools to a single unified multimodal representation via
a learned [FUSION] CLS token.
"""
import torch
import torch.nn as nn


class MultimodalTransformer(nn.Module):
    def __init__(self, embed_dim: int, n_heads: int = 8, n_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=n_heads, dim_feedforward=embed_dim * 4,
            dropout=dropout, batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, attended: dict, fused_summary: torch.Tensor):
        """attended: {mod: (B, D)}, fused_summary: (B, D) from adaptive fusion.
        Returns: unified representation (B, D)."""
        tokens = list(attended.values()) + [fused_summary]
        seq = torch.stack(tokens, dim=1)  # (B, M+1, D)
        cls = self.cls_token.expand(seq.size(0), -1, -1)
        seq = torch.cat([cls, seq], dim=1)
        out = self.encoder(seq)
        return self.norm(out[:, 0, :])  # pooled CLS representation
