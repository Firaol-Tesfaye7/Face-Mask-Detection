"""FastAPI application entry point.  Run:  uvicorn app.main:app --port 8000  (from backend/)"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .config import CORS_ORIGINS, MODEL_PATH
from .face_detection import DetectorLoadError, load_detector
from .model_loader import ModelLoadError, load_model
from .routes import health, prediction

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("face_mask.api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model_bundle = None
    app.state.model_error = None
    app.state.face_detector = None
    app.state.detector_error = None
    try:
        app.state.model_bundle = load_model(MODEL_PATH)
    except ModelLoadError as exc:
        # Keep the server up so /health can explain what is wrong.
        app.state.model_error = str(exc)
        logger.error("%s", exc)
    try:
        app.state.face_detector = load_detector()
    except DetectorLoadError as exc:
        app.state.detector_error = str(exc)
        logger.error("%s", exc)
    yield


app = FastAPI(
    title="Face Mask Detection API",
    description="Face detection + CNN mask classification: single images, multiple faces and webcam frames.",
    version="1.0.0",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)
app.include_router(health.router)
app.include_router(prediction.router)
