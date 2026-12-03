import io

import numpy as np
import pytest
import torch
from PIL import Image

from preprocessing.image_processor import preprocess_image
from preprocessing.text_processor import preprocess_text
from preprocessing.audio_processor import preprocess_audio
from ml.pipeline import run_multimodal_analysis, get_model


def _fake_image_bytes():
    img = Image.fromarray((np.random.rand(64, 64, 3) * 255).astype("uint8"))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _fake_wav_bytes(seconds=1.0, sr=16000):
    import soundfile as sf
    t = np.linspace(0, seconds, int(sr * seconds))
    wave = 0.1 * np.sin(2 * np.pi * 440 * t).astype("float32")
    buf = io.BytesIO()
    sf.write(buf, wave, sr, format="WAV")
    return buf.getvalue()


def test_image_preprocessing_shape():
    out = preprocess_image(_fake_image_bytes(), run_ocr_flag=False)
    assert out["embedding"].shape[0] == 1
    assert out["quality"].shape == (1, 4)


def test_text_preprocessing_shape():
    out = preprocess_text("This is a test sentence for NEXUS AI.")
    assert out["embedding"].shape[0] == 1
    assert out["word_count"] == 8


def test_text_empty_raises():
    with pytest.raises(ValueError):
        preprocess_text("   ")


def test_multimodal_analysis_text_only():
    processed = {"text": preprocess_text("Breaking news: real event happened today.")}
    result = run_multimodal_analysis(processed)
    assert result["prediction"] in ("credible", "needs_review")
    assert "text" in result["reliability_scores"]
    assert set(result["missing_modalities"]) == {"image", "audio", "video", "document"}
    assert abs(sum(result["fusion_weights"].values()) - 1.0) < 1e-3
    assert "output" in result
    assert result["output"]["summary"]["prediction"] == result["prediction"]
    assert result["output"]["status"] in {"completed", "warning"}
    assert "evidence" in result["output"]
    assert "insights" in result["output"]


def test_multimodal_analysis_image_and_text():
    processed = {
        "image": preprocess_image(_fake_image_bytes(), run_ocr_flag=False),
        "text": preprocess_text("A short caption describing the image."),
    }
    result = run_multimodal_analysis(processed)
    assert set(result["available_modalities"]) == {"image", "text"}
    assert set(result["reliability_scores"].keys()) == {"image", "text"}
    assert abs(sum(result["fusion_weights"].values()) - 1.0) < 1e-3


def test_missing_modality_no_crash():
    # only one modality present -- system must not require all four
    processed = {"text": preprocess_text("Single modality test.")}
    result = run_multimodal_analysis(processed)
    assert len(result["available_modalities"]) == 1


def test_no_modality_raises():
    with pytest.raises(ValueError):
        run_multimodal_analysis({})


def test_model_forward_gradients_flow_to_trainable_parts():
    """Ensures the proposed trainable components actually receive gradients
    (frozen encoders should NOT), verifying this isn't a fake/stubbed path.
    Uses >=2 modalities: softmax gating over a single modality is
    mathematically constant (zero gradient), which is correct behavior,
    not a broken connection."""
    model = get_model()
    text_proc = preprocess_text("gradient flow check")
    image_proc = preprocess_image(_fake_image_bytes(), run_ocr_flag=False)
    raw = {"text": text_proc["embedding"], "image": image_proc["embedding"]}
    quality = {"text": text_proc["quality"], "image": image_proc["quality"]}
    out = model(raw, quality)
    loss = out["logits"].sum()
    loss.backward()
    grad_found = any(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in model.fusion.parameters()
    )
    assert grad_found, "AdaptiveFusion module received no gradient -- pipeline is not truly connected."
