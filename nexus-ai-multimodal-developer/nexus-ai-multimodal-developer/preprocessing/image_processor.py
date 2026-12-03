"""
Image Preprocessing Pipeline
==============================
Upload -> validate -> resize/normalize -> ViT (or fallback CNN) features
-> OCR -> quality assessment. OCR uses pytesseract if the `tesseract`
binary is installed on the host (real OCR, not a stub); if it's not
installed, `ocr_text` is returned as None and `ocr_available=False`
rather than fabricating text.
"""
import io
import logging

import numpy as np
import torch
from PIL import Image

from ml.encoders.image_encoder import ImageEncoder
from preprocessing.quality_processor import image_quality

logger = logging.getLogger("nexus.image_processor")

IMAGE_SIZE = 224
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

MAX_IMAGE_BYTES = 15 * 1024 * 1024
ALLOWED_IMAGE_TYPES = {"JPEG", "PNG", "WEBP", "BMP"}


def get_image_encoder(encoder: ImageEncoder | None = None) -> ImageEncoder:
    if encoder is not None:
        return encoder
    from ml.pipeline import get_model

    return get_model().image_encoder


def validate_image(raw_bytes: bytes) -> Image.Image:
    if len(raw_bytes) == 0:
        raise ValueError("Empty image file.")
    if len(raw_bytes) > MAX_IMAGE_BYTES:
        raise ValueError(f"Image exceeds max size of {MAX_IMAGE_BYTES} bytes.")
    try:
        img = Image.open(io.BytesIO(raw_bytes))
        img.verify()
        img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")  # reopen after verify()
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"Corrupt or unsupported image file: {exc}") from exc
    return img


def run_ocr(img: Image.Image):
    try:
        import pytesseract

        data = pytesseract.image_to_data(img, output_type=pytesseract.Output.DICT)
        words = [w for w in data["text"] if w.strip()]
        confs = [float(c) for c, w in zip(data["conf"], data["text"]) if w.strip() and c not in ("-1",)]
        text = " ".join(words)
        avg_conf = (sum(confs) / len(confs) / 100.0) if confs else 0.0
        return text, avg_conf, True
    except Exception as exc:  # noqa: BLE001
        logger.info("OCR unavailable/failed (%s) -- tesseract may not be installed.", exc)
        return None, 0.0, False


def enhance_image(img: Image.Image) -> tuple[Image.Image, dict]:
    """Reduce blur/noise and improve contrast while preserving the original for evidence."""
    try:
        import cv2

        rgb = np.array(img)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        denoised = cv2.fastNlMeansDenoisingColored(bgr, None, 6, 6, 7, 21)
        lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced_l = clahe.apply(l_channel)
        enhanced = cv2.cvtColor(cv2.merge((enhanced_l, a_channel, b_channel)), cv2.COLOR_LAB2BGR)
        enhanced = cv2.addWeighted(enhanced, 1.35, cv2.GaussianBlur(enhanced, (0, 0), 1.0), -0.35, 0)
        enhanced_rgb = cv2.cvtColor(enhanced, cv2.COLOR_BGR2RGB)
        gray_before = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        gray_after = cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY)
        blur_before = float(cv2.Laplacian(gray_before, cv2.CV_64F).var())
        blur_after = float(cv2.Laplacian(gray_after, cv2.CV_64F).var())
        improvement = max(0.0, min(1.0, (blur_after - blur_before) / max(blur_after, 1.0)))
        return Image.fromarray(enhanced_rgb), {
            "denoise_applied": True,
            "contrast_enhancement_applied": True,
            "sharpening_applied": True,
            "estimated_quality_improvement": round(improvement, 4),
        }
    except Exception as exc:  # noqa: BLE001
        logger.info("Image enhancement unavailable: %s", exc)
        return img, {
            "denoise_applied": False,
            "contrast_enhancement_applied": False,
            "sharpening_applied": False,
            "estimated_quality_improvement": 0.0,
        }


def preprocess_image(
    raw_bytes: bytes, run_ocr_flag: bool = True, encoder: ImageEncoder | None = None
) -> dict:
    img = validate_image(raw_bytes)
    enhanced_img, enhancement = enhance_image(img)
    arr = np.array(img)

    resized = img.resize((IMAGE_SIZE, IMAGE_SIZE))
    tensor = torch.from_numpy(np.array(resized)).permute(2, 0, 1).float() / 255.0
    tensor = (tensor - IMAGENET_MEAN) / IMAGENET_STD
    tensor = tensor.unsqueeze(0)  # (1, 3, 224, 224)

    encoder = get_image_encoder(encoder)
    encoder.eval()
    with torch.no_grad():
        device = next(encoder.parameters()).device
        embedding = encoder(tensor.to(device)).detach().cpu()

    ocr_text, ocr_conf, ocr_available = (None, 0.0, False)
    if run_ocr_flag:
        ocr_text, ocr_conf, ocr_available = run_ocr(enhanced_img)

    quality = image_quality(arr)

    return {
        "embedding": embedding,
        "quality": quality,
        "width": img.width,
        "height": img.height,
        "ocr_text": ocr_text,
        "ocr_available": ocr_available,
        "ocr_confidence": round(ocr_conf, 4),
        "enhancement": enhancement,
        "detected_objects": [],  # populated by object_detection service if YOLO is enabled
        "encoder_backend": encoder.backend_name,
    }
