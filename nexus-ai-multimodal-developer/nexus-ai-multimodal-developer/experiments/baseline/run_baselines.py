"""
Baseline Fusion Comparison (Section 21)
==========================================
Runs the same synthetic multimodal batch through:
  1. Single-modality baseline
  2. Concatenation baseline
  3. Equal-weight fusion baseline
  4. Standard attention fusion baseline
  5. Proposed: reliability-aware Adaptive Fusion

...through an identical downstream classifier head, and reports parameter
count + output shape for each, as a template for real accuracy comparison
once trained on a labeled dataset (swap synthetic_batch for a real loader).

Usage:
    PYTHONPATH=. python experiments/baseline/run_baselines.py
"""
import json

import torch
import torch.nn as nn

from ml.fusion.adaptive_fusion import (
    AdaptiveFusion, SingleModalityBaseline, ConcatFusionBaseline,
    EqualWeightFusionBaseline, AttentionFusionBaseline,
)
from ml.heads.prediction_head import PredictionHead
from ml.projection.projection_layers import COMMON_EMBEDDING_DIM


def make_projected_batch(batch_size=8, embed_dim=COMMON_EMBEDDING_DIM):
    return {
        "image": torch.randn(batch_size, embed_dim),
        "text": torch.randn(batch_size, embed_dim),
        "audio": torch.randn(batch_size, embed_dim),
        "video": torch.randn(batch_size, embed_dim),
    }


def count_params(*modules) -> int:
    return sum(p.numel() for m in modules for p in m.parameters())


def run():
    embed_dim = COMMON_EMBEDDING_DIM
    projected = make_projected_batch(embed_dim=embed_dim)
    head = PredictionHead(embed_dim, num_classes=2)

    results = {}

    single = SingleModalityBaseline()
    out = head(single(projected, primary="image"))
    results["baseline_1_single_modality"] = {
        "output_shape": list(out.shape), "params": count_params(head),
    }

    concat = ConcatFusionBaseline(embed_dim, max_modalities=4)
    out = head(concat(projected))
    results["baseline_2_concatenation"] = {
        "output_shape": list(out.shape), "params": count_params(concat, head),
    }

    equal = EqualWeightFusionBaseline()
    out = head(equal(projected))
    results["baseline_3_equal_weight"] = {
        "output_shape": list(out.shape), "params": count_params(equal, head),
    }

    attn = AttentionFusionBaseline(embed_dim)
    out = head(attn(projected))
    results["baseline_4_attention_fusion"] = {
        "output_shape": list(out.shape), "params": count_params(attn, head),
    }

    # Proposed: reliability-aware adaptive fusion (needs reliability scores too)
    adaptive = AdaptiveFusion(embed_dim)
    reliability = {k: torch.rand(8, 1) for k in projected}
    fused, weights = adaptive(projected, reliability)
    out = head(fused)
    results["proposed_adaptive_fusion"] = {
        "output_shape": list(out.shape), "params": count_params(adaptive, head),
        "example_fusion_weights": {k: round(v[0].item(), 4) for k, v in weights.items()},
    }

    print(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    run()
