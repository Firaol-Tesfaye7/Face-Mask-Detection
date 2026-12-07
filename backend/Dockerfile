# NOT BUILT OR TESTED in the development environment (Docker was not available). Build from the project root:
#   docker build -f backend/Dockerfile -t face-mask-backend .
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY backend/requirements.txt backend/requirements.txt
RUN pip install --no-cache-dir -r backend/requirements.txt
COPY backend backend
COPY models/face_mask_detectors.h5 models/face_mask_detectors.h5
COPY models/face_detector models/face_detector
ENV MODEL_PATH=/app/models/face_mask_detectors.h5 FACE_DETECTOR_DIR=/app/models/face_detector TF_CPP_MIN_LOG_LEVEL=2
WORKDIR /app/backend
EXPOSE 8000
# one worker: each worker would load its own copy of TensorFlow and the models
CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
