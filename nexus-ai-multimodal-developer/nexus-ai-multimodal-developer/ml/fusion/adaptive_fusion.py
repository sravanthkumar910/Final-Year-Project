"""
Adaptive Fusion (proposed NEXUS component)
============================================
Fused = sum_m( softmax(gate(embedding_m, reliability_m)) * embedding_m )

Weights are learned (a small gating network conditioned on reliability, not
just the raw reliability score itself) and always normalize over the
AVAILABLE modalities only -- missing modalities never contribute and are
never replaced with fake values.

Also implements the baseline fusion strategies required for research
comparison (Section 21 of the spec): single-modality, concatenation,
equal-weight, and plain attention-based fusion.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class AdaptiveFusion(nn.Module):
    def __init__(self, embed_dim: int):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(embed_dim + 1, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 1),
        )

    def forward(self, projected: dict, reliability: dict):
        """projected: {mod: (B, D)}, reliability: {mod: (B, 1)} -- only for
        available modalities. Returns (fused: (B, D), weights: {mod: (B,)})."""
        mods = list(projected.keys())
        gate_logits = []
        for m in mods:
            gate_in = torch.cat([projected[m], reliability[m]], dim=-1)
            gate_logits.append(self.gate(gate_in))  # (B, 1)
        logits = torch.cat(gate_logits, dim=-1)  # (B, num_available)
        weights = F.softmax(logits, dim=-1)  # normalized over AVAILABLE modalities only

        stacked = torch.stack([projected[m] for m in mods], dim=1)  # (B, num_available, D)
        fused = (stacked * weights.unsqueeze(-1)).sum(dim=1)  # (B, D)
        weight_dict = {m: weights[:, i] for i, m in enumerate(mods)}
        return fused, weight_dict


# ---------------------------------------------------------------------------
# Baselines (Section 21) -- used by experiments/baseline/ for comparison
# ---------------------------------------------------------------------------

class SingleModalityBaseline(nn.Module):
    """Baseline 1: use only one chosen modality's projected embedding."""

    def forward(self, projected: dict, primary: str):
        return projected[primary]


class ConcatFusionBaseline(nn.Module):
    """Baseline 2: naive concatenation + linear compression back to embed_dim."""

    def __init__(self, embed_dim: int, max_modalities: int = 4):
        super().__init__()
        self.compress = nn.Linear(embed_dim * max_modalities, embed_dim)
        self.embed_dim = embed_dim

    def forward(self, projected: dict):
        mods = sorted(projected.keys())
        parts = [projected[m] for m in mods]
        batch = parts[0].size(0)
        pad_needed = self.compress.in_features // self.embed_dim - len(parts)
        if pad_needed > 0:
            parts += [torch.zeros_like(parts[0])] * pad_needed
        concat = torch.cat(parts, dim=-1)
        return self.compress(concat)


class EqualWeightFusionBaseline(nn.Module):
    """Baseline 3: simple average across available modalities."""

    def forward(self, projected: dict):
        stacked = torch.stack(list(projected.values()), dim=1)
        return stacked.mean(dim=1)


class AttentionFusionBaseline(nn.Module):
    """Baseline 4: standard (non-reliability-aware) self-attention fusion."""

    def __init__(self, embed_dim: int, n_heads: int = 4):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim, n_heads, batch_first=True)

    def forward(self, projected: dict):
        stacked = torch.stack(list(projected.values()), dim=1)  # (B, M, D)
        out, _ = self.attn(stacked, stacked, stacked)
        return out.mean(dim=1)
