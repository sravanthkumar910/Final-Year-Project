"""
Device utilities. The whole system must never crash if CUDA is unavailable.
"""
import os
import torch


def get_device() -> torch.device:
    forced = os.getenv("DEVICE", "").strip().lower()
    if forced in ("cuda", "gpu") and torch.cuda.is_available():
        return torch.device("cuda")
    if forced == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


DEVICE = get_device()
