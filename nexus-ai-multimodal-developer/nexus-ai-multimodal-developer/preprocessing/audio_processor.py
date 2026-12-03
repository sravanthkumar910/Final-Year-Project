"""
Audio Preprocessing Pipeline
==============================
Upload -> validate -> load/resample (librosa) -> Whisper transcription
(when enabled/available) -> acoustic embedding (MFCC-based) -> quality.
"""
import io

import numpy as np

from ml.encoders.audio_encoder import AudioEncoder, SAMPLE_RATE
from preprocessing.quality_processor import audio_quality

MAX_AUDIO_BYTES = 25 * 1024 * 1024
MAX_AUDIO_SECONDS = 300


def get_audio_encoder(encoder: AudioEncoder | None = None) -> AudioEncoder:
    if encoder is not None:
        return encoder
    from ml.pipeline import get_model

    return get_model().audio_encoder


def load_audio(raw_bytes: bytes):
    import librosa

    if len(raw_bytes) == 0:
        raise ValueError("Empty audio file.")
    if len(raw_bytes) > MAX_AUDIO_BYTES:
        raise ValueError(f"Audio exceeds max size of {MAX_AUDIO_BYTES} bytes.")
    try:
        waveform, sr = librosa.load(io.BytesIO(raw_bytes), sr=None, mono=True)
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"Corrupt or unsupported audio file: {exc}") from exc
    duration = len(waveform) / sr if sr else 0
    if duration > MAX_AUDIO_SECONDS:
        raise ValueError(f"Audio exceeds max duration of {MAX_AUDIO_SECONDS}s.")
    return waveform, sr


def reduce_background_noise(waveform: np.ndarray, sr: int) -> tuple[np.ndarray, dict]:
    """Apply conservative spectral gating. It never invents missing speech."""
    if len(waveform) < 64:
        return waveform, {"noise_reduction_applied": False, "estimated_noise_reduction_db": 0.0}
    import librosa

    stft = librosa.stft(waveform, n_fft=1024, hop_length=256)
    magnitude = np.abs(stft)
    noise_floor = np.percentile(magnitude, 20, axis=1, keepdims=True)
    gain = np.clip((magnitude - 1.15 * noise_floor) / np.maximum(magnitude, 1e-8), 0.12, 1.0)
    cleaned = librosa.istft(stft * gain, hop_length=256, length=len(waveform))
    before_rms = float(np.sqrt(np.mean(waveform.astype(np.float64) ** 2)))
    after_rms = float(np.sqrt(np.mean(cleaned.astype(np.float64) ** 2)))
    reduction_db = max(0.0, 20.0 * np.log10((before_rms + 1e-8) / (after_rms + 1e-8)))
    peak = float(np.max(np.abs(cleaned))) if cleaned.size else 0.0
    if peak > 0.999:
        cleaned = cleaned * (0.999 / peak)
    return cleaned.astype(np.float32), {
        "noise_reduction_applied": True,
        "estimated_noise_reduction_db": round(float(reduction_db), 2),
    }


def preprocess_audio(
    raw_bytes: bytes, transcribe: bool = True, encoder: AudioEncoder | None = None
) -> dict:
    waveform, sr = load_audio(raw_bytes)
    cleaned_waveform, enhancement = reduce_background_noise(waveform, sr)
    encoder = get_audio_encoder(encoder)

    import torch
    with torch.no_grad():
        embedding = encoder.acoustic_embedding(cleaned_waveform, sr).detach().cpu()

    transcription, transcription_available = (None, False)
    if transcribe:
        transcription, transcription_available = encoder.transcribe(cleaned_waveform, sr)

    quality = audio_quality(cleaned_waveform, sr)
    profile_bins = 96
    waveform_profile = []
    for index in range(profile_bins):
        start = int(index * len(cleaned_waveform) / profile_bins)
        end = max(start + 1, int((index + 1) * len(cleaned_waveform) / profile_bins))
        segment = cleaned_waveform[start:end]
        waveform_profile.append(round(float(np.max(np.abs(segment))), 4))

    return {
        "embedding": embedding,
        "quality": quality,
        "duration_seconds": round(len(waveform) / sr, 2) if sr else 0,
        "sample_rate": sr,
        "waveform_profile": waveform_profile,
        "enhancement": enhancement,
        "transcription": transcription,
        "transcription_available": transcription_available,
    }
