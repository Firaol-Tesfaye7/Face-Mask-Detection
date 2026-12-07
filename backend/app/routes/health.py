from fastapi import APIRouter, Request

from ..config import CLASS_NAMES, DECISION_THRESHOLD, IMG_SIZE

router = APIRouter(tags=["health"])


@router.get("/health")
def health(request: Request) -> dict:
    bundle = getattr(request.app.state, "model_bundle", None)
    error = getattr(request.app.state, "model_error", None)
    return {
        "status": "ok" if bundle is not None and getattr(request.app.state, "face_detector", None) is not None else "degraded",
        "model_loaded": bundle is not None,
        "model_file": bundle.path.name if bundle else None,
        "model_parameters": bundle.parameters if bundle else None,
        "input_size": [IMG_SIZE, IMG_SIZE, 3],
        "classes": {"0": CLASS_NAMES[0], "1": CLASS_NAMES[1]},
        "decision_threshold": DECISION_THRESHOLD,
        "face_detector_loaded": getattr(request.app.state, "face_detector", None) is not None,
        "face_detector": getattr(getattr(request.app.state, "face_detector", None), "name", None),
        "error": error or getattr(request.app.state, "detector_error", None),
    }
