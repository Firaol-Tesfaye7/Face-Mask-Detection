# PROJECT_README: Installation, Configuration, Running, Testing (complete project)

Commands are for **Windows 11 (PowerShell)**.

> **Honest status.** Built and tested on **Linux (Python 3.12.3, Node 22)**. The Windows commands are standard but were **not run on Windows**.
> The live webcam was tested with a **fake camera video**, not a real webcam. The Docker files were **not built** (Docker was not available).

## 1. What you need

| Tool | Version tested | Download |
|---|---|---|
| Python | 3.12.3 (3.10 to 3.12 expected to work; 3.13 untested) | https://www.python.org/downloads/ (tick **Add python.exe to PATH**) |
| Node.js | 22.x (20 LTS or newer is fine for Next.js 14) | https://nodejs.org/ |
| Browser | Chromium-based browser tested (Chrome, Edge) | |
| Disk | about 1.5 GB | |

## 2. Layout

```
backend/app/        main.py, config.py, preprocessing.py, model_loader.py, prediction.py,
                    face_detection.py, pipeline.py, routes/{health,prediction}.py
backend/tests/      pytest tests + live_api_check.py
frontend/           Next.js 14: app/page.tsx, components/{photo-panel,webcam-detector,face-overlay,backend-status}.tsx, lib/api.ts
training/           download_dataset.py, prepare_dataset.py, train.py, evaluate.py, build_crop_cache.py, finetune.py,
                    evaluate_detection.py, evaluate_robustness.py, evaluate_multiface.py
models/             face_mask_detectors.h5 (final), face_mask_detectors_v1_baseline.h5 (50% model), face_detector/ (SSD files, Haar xml for comparison)
dataset/raw/        original images (never modified);  dataset/processed/  splits + split_manifest.csv (ZIP: test split only)
results/            all measured results, logs, samples
documentation/      report (.docx) and figures
scripts/            benchmark.py, make_figures_100.py, make_fake_camera.py, e2e_ui_check.py, make_diagrams.py
```

## 3. Quick start (included models and dataset)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1          # if blocked: Set-ExecutionPolicy -Scope Process Bypass
python -m pip install --upgrade pip
pip install -r backend\requirements.txt

cd backend
python -m uvicorn app.main:app --port 8000        # leave this window open
# http://localhost:8000/health   http://localhost:8000/docs
```

Second PowerShell window:

```powershell
cd frontend
npm install
npm run dev                                       # http://localhost:3000
```

The badge must read **Backend online · model and face detector loaded**. For a production-style run use `npm run build` then `npm start`.

## 4. Using the application

- **Photo tab:** choose or drop an image. *Find faces* (default) draws a box on every face with label and confidence and shows counts;
  the threshold slider changes how sure the face detector must be. *Whole image only* is the first-milestone mode (use a cropped single face).
- **Live webcam tab:** press **Start camera**, allow camera access, choose the maximum updates per second (2, 4, 8) and the threshold. Counters show faces, with mask, without mask,
  round-trip time and updates per second. **Stop camera** releases the camera. The camera works on `http://localhost` or over HTTPS only (browser rule).

## 5. Configuration

| Setting | Where | Default |
|---|---|---|
| `NEXT_PUBLIC_API_URL` | `frontend/.env.local` (copy `.env.example`); fixed at build time | `http://localhost:8000` |
| `MODEL_PATH` | environment variable (backend) | `models/face_mask_detectors.h5` |
| `FACE_DETECTOR_DIR` | environment variable (backend) | `models/face_detector` |
| `MAX_UPLOAD_MB` | environment variable | `5` |
| `CORS_ORIGINS` | environment variable, comma separated | `http://localhost:3000,http://127.0.0.1:3000` |

Fixed in `backend/app/config.py` (shared by training and API): image size 200, scale 1/255, classes `0 = with_mask`, `1 = without_mask`, decision threshold 0.5,
detector threshold 0.5, minimum face 20 px, **crop margin 0.4**, at most 20 faces per image.

## 6. API

| Endpoint | Purpose |
|---|---|
| `GET /health` | status, `model_loaded`, `face_detector_loaded`, class mapping, load errors |
| `POST /predict-image` | form field `file`; classifies the **whole image** as one face |
| `POST /detect-faces?threshold=0.5` | form field `file` (JPEG/PNG/WebP/BMP, at most 5 MB); finds all faces and classifies each |

`/detect-faces` returns (shape only; values differ per image): `image{width,height}`, `faces[]` with `box{x,y,width,height}` in pixels, `detection_score`, `predicted_class`, `label`,
`confidence`, `confidence_percent`, `raw_score`; `summary{total,with_mask,without_mask}`; `timing_ms{detection,classification,total}`.
Errors: `415` wrong type, `413` too large, `422` empty/corrupt image or threshold outside 0.10 to 0.99, `503` model or face detector not loaded.

```powershell
curl.exe -F "file=@results\samples\fake_camera_scene.png" "http://localhost:8000/detect-faces?threshold=0.5"
```

## 7. Dataset

Source: https://github.com/chandrikadeb7/Face-Mask-Detection (`dataset/`, MIT license, commit `7e500749401bad4bb338790fbdb89b58e41ef2d9`): 2,165 with_mask + 1,930 without_mask files.
The ZIP contains `dataset/raw/`. To download again (about 300 MB, no Git needed): `python training\download_dataset.py --force`.

```powershell
python training\prepare_dataset.py      # about 10 s: verify, remove duplicates, split 70/15/15, leakage check
```

The ZIP contains only `dataset/processed/test/`; run the command above before training or evaluating the train/validation splits (the split is deterministic, seed 42).

## 8. Models and retraining (optional)

- **Final model:** `models/face_mask_detectors.h5` (fine-tuned). **Baseline:** `models/face_mask_detectors_v1_baseline.h5` (the 50% model). Saved with Keras 3.16 / TensorFlow 2.20: keep the pinned versions.
- **Face detector:** `models/face_detector/` (OpenCV ResNet-10 SSD). It needs OpenCV 4.x; `requirements.txt` pins `opencv-python-headless<5` because OpenCV 5 removed the Caffe loader.
- Retrain the baseline (about 16 min on one CPU core): `python training\train.py --fresh` (this overwrites `face_mask_detectors.h5`: copy it to `face_mask_detectors_v1_baseline.h5` first).
- Fine-tune (about 3 steps, about 15 min on one core):

```powershell
python training\build_crop_cache.py --split validation
python training\build_crop_cache.py --split train        # re-run until it prints DONE (resumable)
python training\finetune.py --fresh                      # writes models\face_mask_detectors_v2_candidate.h5
```

Retraining on another machine gives slightly different numbers; re-run the evaluations and quote your own results.

## 9. Testing and reproducing the results

```powershell
python -m pytest -q                                      # 29 tests (needs both models)
# with the backend running, in another window:
python backend\tests\live_api_check.py --n 25            # real HTTP check, writes results\api_tests\live_api_results.json

python training\evaluate.py --split test                 # whole-image metrics of the model in models\face_mask_detectors.h5
python training\evaluate_detection.py --split validation --model models\face_mask_detectors.h5 --tag _v2 --max-margin 0.5
python training\evaluate_detection.py --split test --model models\face_mask_detectors.h5 --tag _v2
python training\evaluate_robustness.py --model models\face_mask_detectors.h5 --tag _v2    # 12 simulated conditions (about 6 min)
python training\evaluate_multiface.py --examples          # artificial group images + annotated examples
python scripts\benchmark.py                              # speed on YOUR machine
```

Browser test with a fake webcam (needs `pip install playwright`, `playwright install chromium`, ffmpeg, both servers running):
`python scripts\make_fake_camera.py` then `python scripts\e2e_ui_check.py`.

## 10. Production and deployment notes

- Frontend: `npm run build` then `npm start`; set `NEXT_PUBLIC_API_URL` before building.
- Backend: run **one** Uvicorn worker (each worker loads its own TensorFlow copy). Set `CORS_ORIGINS` to the real frontend address.
- The browser only allows camera access on `localhost` or HTTPS: put both services behind a reverse proxy with HTTPS for any other address.
- `backend/Dockerfile`, `frontend/Dockerfile` and `docker-compose.yml` are provided but were **never built or run**; treat them as a starting point.
- The backend processes frames in memory and does not store them. Add authentication and rate limiting before exposing it publicly.

## 11. Troubleshooting

| Problem | Fix |
|---|---|
| `Activate.ps1 cannot be loaded` | `Set-ExecutionPolicy -Scope Process Bypass` |
| Badge: **Backend offline** | Backend not running or wrong `NEXT_PUBLIC_API_URL`; open http://localhost:8000/health |
| Badge: **model or face detector missing** | Open `/health`; the `error` field says which file failed |
| `readNetFromCaffe` missing / AttributeError | OpenCV 5 installed: `pip install "opencv-python-headless>=4.9,<5"` |
| No camera / permission denied | Allow the camera in the browser address bar; close other apps using it; use `http://localhost:3000` |
| Camera works but updates are slow | Lower the speed setting; close other programs; the models run on the CPU |
| `No matching distribution found for tensorflow` | Use 64-bit Python 3.10 to 3.12 |
| Browser CORS error | Frontend must run on port 3000, or set `CORS_ORIGINS` |
