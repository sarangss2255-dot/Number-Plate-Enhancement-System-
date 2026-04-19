from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from enhancement import MANUAL_TECHNIQUES, PlateEnhancer
from utils import result_to_dict

app = FastAPI(
    title="Context-Aware Number Plate Enhancement API",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

enhancer = PlateEnhancer()


@app.get("/health")
def health() -> dict:
    """Return API status and available enhancement capabilities."""
    return {
        "status": "ok",
        "manual_techniques": sorted(MANUAL_TECHNIQUES),
        "tensorflow_available": enhancer.ai_classifier.tensorflow_available,
        "ai_model_loaded": enhancer.ai_classifier.model is not None,
    }


@app.post("/enhance-image")
async def enhance_image(
    file: UploadFile = File(...),
    mode: str = Form("auto"),
    technique: str | None = Form(None),
    use_ai: bool = Form(False),
) -> dict:
    """Enhance an uploaded image using auto context detection or manual selection."""
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Please upload a valid image file.")

    try:
        image_bytes = await file.read()
        if not image_bytes:
            raise HTTPException(status_code=400, detail="Uploaded image is empty.")

        result = enhancer.enhance(
            image_bytes=image_bytes,
            mode=mode,
            technique=technique,
            use_ai=use_ai,
        )
        return result_to_dict(result)
    except HTTPException:
        raise
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except Exception as error:
        raise HTTPException(status_code=500, detail="Image enhancement failed.") from error


@app.post("/upload-image")
async def upload_image(file: UploadFile = File(...)) -> dict:
    """Backward-compatible endpoint that runs the new pipeline in auto mode."""
    return await enhance_image(file=file, mode="auto", technique=None, use_ai=False)
