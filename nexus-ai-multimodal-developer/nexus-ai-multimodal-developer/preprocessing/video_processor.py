"""
Video Preprocessing Pipeline
==============================
Validate -> configurable frame sampling (OpenCV, NUM_FRAMES env var) ->
per-frame resize/normalize -> VideoEncoder (frame embeddings + temporal
transformer) -> quality assessment. Does NOT decode every frame.
"""
import os
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from ml.encoders.video_encoder import VideoEncoder, sample_frames
from preprocessing.image_processor import IMAGENET_MEAN, IMAGENET_STD, IMAGE_SIZE
from preprocessing.quality_processor import video_quality

MAX_VIDEO_BYTES = 200 * 1024 * 1024


def get_video_encoder(encoder: VideoEncoder | None = None) -> VideoEncoder:
    if encoder is not None:
        return encoder
    from ml.pipeline import get_model

    return get_model().video_encoder


def _frame_to_tensor(frame: np.ndarray) -> torch.Tensor:
    img = Image.fromarray(frame).resize((IMAGE_SIZE, IMAGE_SIZE))
    t = torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 255.0
    return (t - IMAGENET_MEAN) / IMAGENET_STD


def _motion_profile(frames: list) -> list[float]:
    """Return normalized frame-to-frame pixel-change scores for a compact timeline."""
    if len(frames) < 2:
        return []

    scores = []
    previous = frames[0]
    for current in frames[1:]:
        previous_gray = np.asarray(
            Image.fromarray(previous).convert("L").resize((64, 64)),
            dtype=np.float32,
        )
        current_gray = np.asarray(
            Image.fromarray(current).convert("L").resize((64, 64)),
            dtype=np.float32,
        )
        scores.append(round(float(np.mean(np.abs(current_gray - previous_gray)) / 255.0), 4))
        previous = current
    return scores


def preprocess_video(
    raw_bytes: bytes,
    num_frames: int = None,
    filename: str = "video.mp4",
    encoder: VideoEncoder | None = None,
) -> dict:
    if len(raw_bytes) == 0:
        raise ValueError("Empty video file.")
    if len(raw_bytes) > MAX_VIDEO_BYTES:
        raise ValueError(f"Video exceeds max size of {MAX_VIDEO_BYTES} bytes.")

    num_frames = num_frames or int(os.getenv("NUM_FRAMES", "8"))

    suffix = Path(filename).suffix.lower() or ".mp4"
    if suffix not in {".mp4", ".avi", ".mov"}:
        raise ValueError("Unsupported video format. Use MP4, AVI, or MOV.")

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(raw_bytes)
            tmp_path = tmp.name
        try:
            frames = sample_frames(tmp_path, num_frames)
        except Exception as exc:  # noqa: BLE001
            raise ValueError(f"Corrupt or unsupported video file: {exc}") from exc
    finally:
        if tmp_path:
            try:
                os.unlink(tmp_path)
            except FileNotFoundError:
                pass

    frame_tensors = torch.stack([_frame_to_tensor(f) for f in frames]).unsqueeze(0)  # (1, T, 3, H, W)

    encoder = get_video_encoder(encoder)
    encoder.eval()
    with torch.no_grad():
        device = next(encoder.parameters()).device
        embedding = encoder(frame_tensors.to(device)).detach().cpu()

    avg_sharpness = float(np.mean([f.astype(np.float32).std() / 128.0 for f in frames]))
    quality = video_quality(len(frames), num_frames, avg_sharpness)
    motion_profile = _motion_profile(frames)
    enhanced_frames = []
    enhancement_applied = False
    try:
        import cv2

        for frame in frames:
            bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            denoised = cv2.fastNlMeansDenoisingColored(bgr, None, 4, 4, 7, 21)
            sharpened = cv2.addWeighted(denoised, 1.25, cv2.GaussianBlur(denoised, (0, 0), 0.8), -0.25, 0)
            enhanced_frames.append(cv2.cvtColor(sharpened, cv2.COLOR_BGR2RGB))
        enhancement_applied = True
        frames = enhanced_frames
        motion_profile = _motion_profile(frames)
    except Exception:
        pass

    return {
        "embedding": embedding,
        "quality": quality,
        "frames_sampled": len(frames),
        "frames_requested": num_frames,
        "motion_profile": motion_profile,
        "enhancement": {
            "frame_denoising_applied": enhancement_applied,
            "frame_sharpening_applied": enhancement_applied,
            "frames_enhanced": len(frames) if enhancement_applied else 0,
        },
    }
