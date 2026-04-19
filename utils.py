import base64
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np


@dataclass(frozen=True)
class EnhancementResult:
    """Structured output returned by the enhancement pipeline."""

    mode: str
    technique_used: str
    processing_time: float
    enhanced_image_base64: str
    metrics: dict[str, float]
    ai_prediction: str | None = None


def decode_image(image_bytes: bytes) -> np.ndarray:
    """Decode uploaded image bytes into an OpenCV BGR image."""
    data = np.frombuffer(image_bytes, np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Uploaded file is not a readable image.")
    return image


def resize_for_processing(image: np.ndarray, max_width: int = 1200) -> np.ndarray:
    """Resize large images to keep enhancement fast and memory usage predictable."""
    height, width = image.shape[:2]
    if width <= max_width:
        return image
    ratio = max_width / float(width)
    return cv2.resize(image, (max_width, int(height * ratio)), interpolation=cv2.INTER_AREA)


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert an OpenCV BGR image to grayscale."""
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def encode_jpeg_base64(image: np.ndarray) -> str:
    """Encode an enhanced grayscale image as base64 JPEG for JSON transport."""
    success, buffer = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 94])
    if not success:
        raise ValueError("Could not encode enhanced image.")
    return base64.b64encode(buffer.tobytes()).decode("utf-8")


def result_to_dict(result: EnhancementResult) -> dict[str, Any]:
    """Convert the processing dataclass into the API response schema."""
    return {
        "mode": result.mode,
        "technique_used": result.technique_used,
        "processing_time": result.processing_time,
        "enhanced_image_base64": result.enhanced_image_base64,
        "image_mime_type": "image/jpeg",
        "metrics": result.metrics,
        "ai_prediction": result.ai_prediction,
    }
