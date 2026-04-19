import time

import cv2
import numpy as np

from ai_model import ImageConditionClassifier
from utils import (
    EnhancementResult,
    decode_image,
    encode_jpeg_base64,
    resize_for_processing,
    to_grayscale,
)


MANUAL_TECHNIQUES = {
    "histogram_equalization",
    "clahe",
    "sharpening",
    "noise_reduction",
    "edge_enhancement",
}


class PlateEnhancer:
    """OpenCV enhancement engine with auto and manual processing modes."""

    blur_threshold = 120.0
    brightness_threshold = 92.0
    noise_threshold = 13.0

    def __init__(self, ai_classifier: ImageConditionClassifier | None = None) -> None:
        """Initialize the enhancer with an optional TensorFlow classifier."""
        self.ai_classifier = ai_classifier or ImageConditionClassifier()

    def enhance(
        self,
        image_bytes: bytes,
        mode: str = "auto",
        technique: str | None = None,
        use_ai: bool = False,
    ) -> EnhancementResult:
        """Enhance a plate image using auto context detection or a manual technique."""
        started = time.perf_counter()
        normalized_mode = mode.lower().strip()
        if normalized_mode not in {"auto", "manual"}:
            raise ValueError("mode must be either 'auto' or 'manual'.")

        image = resize_for_processing(decode_image(image_bytes))
        gray = to_grayscale(image)
        metrics = self.analyze_image(gray)
        ai_prediction: str | None = None

        if normalized_mode == "manual":
            selected = self._validate_manual_technique(technique)
        else:
            ai_prediction = self.ai_classifier.predict(gray) if use_ai else None
            selected = self.choose_auto_technique(metrics, ai_prediction)

        enhanced = self.apply_technique(gray, selected)
        enhanced = self.apply_plate_post_processing(enhanced)
        encoded = encode_jpeg_base64(enhanced)

        return EnhancementResult(
            mode=normalized_mode,
            technique_used=selected,
            processing_time=round(time.perf_counter() - started, 4),
            enhanced_image_base64=encoded,
            metrics={key: round(value, 3) for key, value in metrics.items()},
            ai_prediction=ai_prediction,
        )

    def analyze_image(self, gray: np.ndarray) -> dict[str, float]:
        """Measure blur, brightness, and noise from a grayscale image."""
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        blur_score = float(laplacian.var())
        brightness = float(np.mean(gray))
        noise = self.estimate_noise(gray)
        return {
            "laplacian_variance": blur_score,
            "brightness": brightness,
            "noise_estimate": noise,
        }

    def estimate_noise(self, gray: np.ndarray) -> float:
        """Estimate noise by measuring residual variation after median filtering."""
        median = cv2.medianBlur(gray, 3)
        residual = cv2.absdiff(gray, median)
        return float(np.std(residual))

    def choose_auto_technique(
        self,
        metrics: dict[str, float],
        ai_prediction: str | None = None,
    ) -> str:
        """Select the best enhancement technique from image metrics or AI prediction."""
        if ai_prediction == "low_light":
            return "clahe"
        if ai_prediction == "blur":
            return "sharpening"
        if ai_prediction == "noise":
            return "noise_reduction"

        if metrics["brightness"] < self.brightness_threshold:
            return "clahe"
        if metrics["laplacian_variance"] < self.blur_threshold:
            return "sharpening"
        if metrics["noise_estimate"] > self.noise_threshold:
            return "noise_reduction"
        return "edge_enhancement"

    def apply_technique(self, gray: np.ndarray, technique: str) -> np.ndarray:
        """Apply one supported OpenCV enhancement technique to a grayscale image."""
        if technique == "histogram_equalization":
            return cv2.equalizeHist(gray)

        if technique == "clahe":
            clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
            return clahe.apply(gray)

        if technique == "sharpening":
            kernel = np.array(
                [[0, -1, 0], [-1, 5.2, -1], [0, -1, 0]],
                dtype=np.float32,
            )
            return cv2.filter2D(gray, -1, kernel)

        if technique == "noise_reduction":
            return cv2.medianBlur(gray, 5)

        if technique == "edge_enhancement":
            return self.apply_edge_enhancement(gray)

        raise ValueError(f"Unsupported technique: {technique}")

    def apply_edge_enhancement(self, gray: np.ndarray) -> np.ndarray:
        """Blend Canny edges back into the image to emphasize plate characters."""
        blurred = cv2.GaussianBlur(gray, (3, 3), 0)
        edges = cv2.Canny(blurred, threshold1=70, threshold2=170)
        return cv2.addWeighted(gray, 0.88, edges, 0.28, 0)

    def apply_plate_post_processing(self, gray: np.ndarray) -> np.ndarray:
        """Run dilation and erosion to clean character boundaries after enhancement."""
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        dilated = cv2.dilate(gray, kernel, iterations=1)
        eroded = cv2.erode(dilated, kernel, iterations=1)
        return cv2.morphologyEx(eroded, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8), iterations=1)

    def _validate_manual_technique(self, technique: str | None) -> str:
        """Validate the user-selected manual enhancement technique."""
        selected = (technique or "").lower().strip()
        if selected not in MANUAL_TECHNIQUES:
            valid = ", ".join(sorted(MANUAL_TECHNIQUES))
            raise ValueError(f"manual technique must be one of: {valid}.")
        return selected
