"""
Quality Processor
==================
Computes real, measurable quality indicators per modality. These feed
directly into the Reliability Estimator (Section 11) as the
`quality_metrics` tensor -- always [4] values normalized to roughly [0,1]:
    [primary_quality, secondary_quality, confidence_proxy, corruption_flag]
"""
import numpy as np
import torch


def image_quality(img_array: np.ndarray) -> torch.Tensor:
    """img_array: HxWx3 uint8 RGB."""
    gray = img_array.mean(axis=-1)
    # Blur proxy: variance of Laplacian (higher = sharper)
    lap = np.gradient(np.gradient(gray, axis=0), axis=0) + np.gradient(np.gradient(gray, axis=1), axis=1)
    sharpness = float(np.clip(lap.var() / 500.0, 0, 1))
    brightness = float(np.clip(gray.mean() / 255.0, 0, 1))
    resolution_score = float(np.clip((img_array.shape[0] * img_array.shape[1]) / (512 * 512), 0, 1))
    corrupted = 0.0 if img_array.size > 0 and np.isfinite(img_array).all() else 1.0
    return torch.tensor([[sharpness, brightness, resolution_score, corrupted]], dtype=torch.float32)


def audio_quality(waveform: np.ndarray, sr: int) -> torch.Tensor:
    if waveform.size == 0:
        return torch.tensor([[0.0, 0.0, 0.0, 1.0]], dtype=torch.float32)
    rms = float(np.sqrt(np.mean(waveform.astype(np.float64) ** 2)))
    signal_level = float(np.clip(rms * 10, 0, 1))
    duration_score = float(np.clip(len(waveform) / sr / 5.0, 0, 1))  # cap "good" at 5s+
    peak = float(np.clip(np.max(np.abs(waveform)) if waveform.size else 0, 0, 1))
    clipping = 1.0 if peak >= 0.999 else 0.0
    return torch.tensor([[signal_level, duration_score, peak, clipping]], dtype=torch.float32)


def text_quality(text: str, source: str = "typed") -> torch.Tensor:
    length_score = float(np.clip(len(text.split()) / 50.0, 0, 1))
    alpha_ratio = float(np.clip(sum(c.isalpha() or c.isspace() for c in text) / max(len(text), 1), 0, 1))
    source_confidence = {"typed": 1.0, "ocr": 0.7, "whisper": 0.75}.get(source, 0.6)
    corrupted = 1.0 if len(text.strip()) == 0 else 0.0
    return torch.tensor([[length_score, alpha_ratio, source_confidence, corrupted]], dtype=torch.float32)


def video_quality(num_frames_read: int, num_frames_requested: int, avg_frame_sharpness: float) -> torch.Tensor:
    completeness = float(np.clip(num_frames_read / max(num_frames_requested, 1), 0, 1))
    sharpness = float(np.clip(avg_frame_sharpness, 0, 1))
    dropped_frames = 1.0 if completeness < 0.5 else 0.0
    return torch.tensor([[completeness, sharpness, completeness, dropped_frames]], dtype=torch.float32)
