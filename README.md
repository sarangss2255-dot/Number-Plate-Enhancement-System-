# Context-Aware Number Plate Enhancement Backend

FastAPI service for automatic and manual number plate enhancement using OpenCV, with an optional TensorFlow classifier module for future AI-based condition detection.

## Endpoints

- `GET /health` returns service status, supported techniques, and AI readiness.
- `POST /enhance-image` accepts multipart fields `file`, `mode`, optional `technique`, and optional `use_ai`.
- `POST /upload-image` remains available for backward compatibility and runs auto mode.

## Processing Pipeline

1. Decode uploaded image with OpenCV.
2. Convert to grayscale.
3. Measure blur with Laplacian variance.
4. Estimate noise from the median-filter residual.
5. Analyze brightness with grayscale mean.
6. Apply auto or manual enhancement:
   - Histogram equalization
   - CLAHE
   - Sharpening
   - Noise reduction
   - Edge enhancement
7. Apply Canny edge detection and morphological operations for plate character contrast.
8. Return the enhanced JPEG as base64 JSON.

See `../docs.md` for full code explanation and setup instructions.
