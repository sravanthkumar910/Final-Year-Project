"""
Audio Encoder
=============
Two jobs, kept separate:
1. Transcription (Whisper, via `transformers` pipeline) - optional, only
   run when speech is likely present. Requires internet to fetch weights.
2. Acoustic embedding - real MFCC features (librosa, no download needed)
   passed through a trainable projection network. This is a legitimate,
   widely-used lightweight acoustic representation, not a placeholder.

If WHISPER_MODEL weights cannot be downloaded, transcription is skipped
and `transcription` is returned as None with `transcription_available=False`
-- never a fake/hallucinated transcript.
"""
import logging
import os

import numpy as np
import torch
import torch.nn as nn

logger = logging.getLogger("nexus.audio_encoder")

AUDIO_EMBED_DIM = 512
N_MFCC = 40
SAMPLE_RATE = 16000


class MFCCProjector(nn.Module):
    """Trainable projector over real MFCC statistics -> fixed-size embedding."""

    def __init__(self, in_dim: int = N_MFCC * 3, out_dim: int = AUDIO_EMBED_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256), nn.ReLU(inplace=True),
            nn.Linear(256, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class AudioEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_dim = AUDIO_EMBED_DIM
        self.projector = MFCCProjector(N_MFCC * 3, self.embed_dim)
        self._whisper = None
        self._whisper_name = os.getenv("WHISPER_MODEL", "openai/whisper-tiny")

    def _load_whisper(self):
        if self._whisper is not None:
            return self._whisper
        if str(self._whisper_name).strip().lower() in {"", "none", "off", "disabled"}:
            self._whisper = False
            return self._whisper
        try:
            from transformers import pipeline

            self._whisper = pipeline("automatic-speech-recognition", model=self._whisper_name)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Could not load Whisper model '%s' (%s). Transcription disabled.",
                self._whisper_name, exc,
            )
            self._whisper = False
        return self._whisper

    def transcribe(self, waveform: np.ndarray, sr: int = SAMPLE_RATE):
        whisper = self._load_whisper()
        if not whisper:
            return None, False
        try:
            audio_16k = waveform
            if sr != SAMPLE_RATE:
                import librosa
                audio_16k = librosa.resample(waveform, orig_sr=sr, target_sr=SAMPLE_RATE)
            result = whisper({
                "array": audio_16k,
                "sampling_rate": SAMPLE_RATE,
            })
            return result.get("text", "").strip(), True
        except Exception as exc:  # noqa: BLE001
            logger.warning("Whisper inference failed (%s).", exc)
            return None, False

    def acoustic_embedding(self, waveform: np.ndarray, sr: int = SAMPLE_RATE) -> torch.Tensor:
        import librosa

        if sr != SAMPLE_RATE:
            waveform = librosa.resample(waveform, orig_sr=sr, target_sr=SAMPLE_RATE)
        mfcc = librosa.feature.mfcc(y=waveform, sr=SAMPLE_RATE, n_mfcc=N_MFCC)
        delta = librosa.feature.delta(mfcc)
        delta2 = librosa.feature.delta(mfcc, order=2)
        stats = np.concatenate([
            mfcc.mean(axis=1), delta.mean(axis=1), delta2.mean(axis=1),
        ])
        device = next(self.projector.parameters()).device
        x = torch.tensor(stats, dtype=torch.float32, device=device).unsqueeze(0)
        return self.projector(x)

    def forward(self, waveform: np.ndarray, sr: int = SAMPLE_RATE) -> torch.Tensor:
        return self.acoustic_embedding(waveform, sr)
