"""
Video Encoder
=============
Configurable frame sampling (NUM_FRAMES, default 8) via OpenCV, each frame
passed through the shared ImageEncoder, then aggregated temporally with a
small trainable Transformer encoder layer (stand-in for VideoMAE when a
full pretrained video transformer isn't available offline).
"""
import os
import shutil
import subprocess
import tempfile

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn as nn

from ml.encoders.image_encoder import ImageEncoder

VIDEO_EMBED_DIM = 512


class TemporalAggregator(nn.Module):
    """Real trainable temporal reasoning over per-frame embeddings."""

    def __init__(self, frame_dim: int, out_dim: int = VIDEO_EMBED_DIM, n_heads: int = 4):
        super().__init__()
        self.in_proj = nn.Linear(frame_dim, out_dim)
        layer = nn.TransformerEncoderLayer(
            d_model=out_dim, nhead=n_heads, dim_feedforward=out_dim * 2, batch_first=True
        )
        self.temporal = nn.TransformerEncoder(layer, num_layers=1)
        self.cls_token = nn.Parameter(torch.randn(1, 1, out_dim) * 0.02)

    def forward(self, frame_embeds: torch.Tensor) -> torch.Tensor:
        # frame_embeds: (B, T, frame_dim)
        x = self.in_proj(frame_embeds)
        cls = self.cls_token.expand(x.size(0), -1, -1)
        x = torch.cat([cls, x], dim=1)
        x = self.temporal(x)
        return x[:, 0, :]  # pooled "video-level" representation


def sample_frames(video_path: str, num_frames: int = None) -> np.ndarray:
    """Uniformly sample `num_frames` frames from the video using OpenCV.
    Does NOT decode every frame -- seeks directly to sampled indices."""
    num_frames = num_frames or int(os.getenv("NUM_FRAMES", "8"))
    if num_frames < 1:
        raise ValueError("num_frames must be at least 1")
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    indices = np.linspace(0, max(total - 1, 0), num=num_frames, dtype=int)
    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if ok:
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames:
        frames = _sample_frames_with_ffmpeg(video_path, num_frames)
    if not frames:
        raise ValueError(
            "Could not decode this video. Please upload a playable MP4, AVI, or MOV "
            "encoded with H.264 video and AAC audio."
        )
    return np.stack(frames)  # (T, H, W, 3)


def _sample_frames_with_ffmpeg(video_path: str, num_frames: int) -> list[np.ndarray]:
    """Decode through the system FFmpeg when OpenCV lacks the needed codec."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return []

    with tempfile.TemporaryDirectory() as output_dir:
        pattern = os.path.join(output_dir, "frame_%04d.png")
        command = [
            ffmpeg, "-loglevel", "error", "-i", video_path,
            "-an", "-vf", f"fps=2,format=rgb24", "-frames:v", str(num_frames), "-y", pattern,
        ]
        completed = subprocess.run(command, capture_output=True, text=True, check=False)
        if completed.returncode != 0:
            retry_command = [
                ffmpeg, "-loglevel", "error", "-i", video_path,
                "-an", "-frames:v", str(num_frames), "-y", pattern,
            ]
            completed = subprocess.run(retry_command, capture_output=True, text=True, check=False)
        if completed.returncode != 0:
            return []

        frames = []
        for frame_path in sorted(os.listdir(output_dir)):
            if not frame_path.endswith(".png"):
                continue
            with Image.open(os.path.join(output_dir, frame_path)) as image:
                frames.append(np.asarray(image.convert("RGB")))
        return frames


class VideoEncoder(nn.Module):
    def __init__(self, image_encoder: ImageEncoder = None):
        super().__init__()
        self.image_encoder = image_encoder or ImageEncoder()
        self.embed_dim = VIDEO_EMBED_DIM
        self.temporal = TemporalAggregator(self.image_encoder.embed_dim, self.embed_dim)

    def forward(self, frame_tensor: torch.Tensor) -> torch.Tensor:
        """frame_tensor: (B, T, 3, H, W) preprocessed/normalized frames."""
        b, t = frame_tensor.shape[:2]
        flat = frame_tensor.view(b * t, *frame_tensor.shape[2:])
        with torch.no_grad() if False else torch.enable_grad():
            frame_feats = self.image_encoder(flat)
        frame_feats = frame_feats.view(b, t, -1)
        return self.temporal(frame_feats)
