"""
Cross-Modal Attention (proposed NEXUS component)
==================================================
Standard scaled dot-product multi-head attention where each modality
attends to (Query) all OTHER available modalities (Key/Value), including
itself, learning relationships like Image<->Text, Text<->Audio, etc.

Query, Key, Value, and the resulting attention weights are all exposed so
the API/frontend can visualize cross-modal contribution (Section 13/29).
"""
import torch
import torch.nn as nn


class CrossModalAttention(nn.Module):
    def __init__(self, embed_dim: int, n_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.embed_dim = embed_dim
        self.mha = nn.MultiheadAttention(
            embed_dim, n_heads, dropout=dropout, batch_first=True
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, projected: dict):
        """projected: {mod: (B, D)} for available modalities.
        Returns (attended: {mod: (B, D)}, attn_weights: (B, M, M), modality_order: list)."""
        mods = list(projected.keys())
        seq = torch.stack([projected[m] for m in mods], dim=1)  # (B, M, D) -- Q=K=V source
        attn_out, attn_weights = self.mha(seq, seq, seq, need_weights=True, average_attn_weights=True)
        residual = self.norm(seq + attn_out)  # (B, M, D)
        attended = {m: residual[:, i, :] for i, m in enumerate(mods)}
        return attended, attn_weights, mods  # attn_weights: (B, M, M)
