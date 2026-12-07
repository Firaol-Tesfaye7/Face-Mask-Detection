from fastapi import APIRouter, File, HTTPException, Query, Request, UploadFile
from fastapi.concurrency import run_in_threadpool

from ..config import ALLOWED_CONTENT_TYPES, DETECTION_THRESHOLD, MAX_UPLOAD_BYTES
from ..prediction import predict
from ..pipeline import analyze_image
from ..preprocessing import InvalidImageError, decode_image_bytes, preprocess_bytes

router = APIRouter(tags=["prediction"])


async def _read_upload(file: UploadFile) -> bytes:
    if file.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported file type '{file.content_type}'. Use JPEG, PNG, WebP or BMP.",
        )
    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail=f"File is larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.")
    return data


@router.post("/predict-image")
async def predict_image(request: Request, file: UploadFile = File(...)) -> dict:
    """Classify one face image as with_mask / without_mask.

    The model classifies the WHOLE image; it does not locate faces. Upload a
    cropped face image for meaningful results.
    """
    bundle = getattr(request.app.state, "model_bundle", None)
    if bundle is None:
        raise HTTPException(status_code=503, detail="Model is not loaded. Check GET /health for details.")

    data = await _read_upload(file)

    try:
        batch = preprocess_bytes(data)
    except InvalidImageError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    result = predict(bundle, batch)
    return {
        "filename": file.filename,
        "predicted_class": result.predicted_class,
        "label": result.label,
        "confidence": round(result.confidence, 6),
        "confidence_percent": round(result.confidence * 100, 2),
        "raw_score": round(result.raw_score, 6),
        "inference_time_ms": result.inference_time_ms,
        "note": "Whole-image classification. The model does not locate faces.",
    }


@router.post("/detect-faces")
async def detect_faces(
    request: Request,
    file: UploadFile = File(...),
    threshold: float = Query(DETECTION_THRESHOLD, ge=0.1, le=0.99, description="minimum face-detection confidence"),
) -> dict:
    """Find every face in an image or webcam frame and classify each as with_mask / without_mask.

    Used for uploaded photos and for webcam frames. Coordinates are pixels of the uploaded image.
    """
    bundle = getattr(request.app.state, "model_bundle", None)
    detector = getattr(request.app.state, "face_detector", None)
    if bundle is None:
        raise HTTPException(status_code=503, detail="Model is not loaded. Check GET /health for details.")
    if detector is None:
        raise HTTPException(status_code=503, detail="Face detector is not loaded. Check GET /health for details.")

    data = await _read_upload(file)
    try:
        bgr = decode_image_bytes(data)
    except InvalidImageError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    result = await run_in_threadpool(analyze_image, bundle, detector, bgr, threshold)
    result["filename"] = file.filename
    return result
