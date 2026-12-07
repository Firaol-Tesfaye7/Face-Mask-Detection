# PROJECT_ANALYSIS: Complete Project (100%): Architecture, Results, Status and Limitations

Every number below is read from a file in `results/` produced by the code in this project. Where something was **not** tested, it says so.

## 1. Implementation status

| Feature | Status | Evidence |
|---|---|---|
| Dataset download, verification, de-duplication, leak-free split | Done | `results/evaluation/dataset_report.json` |
| Shared OpenCV/NumPy preprocessing | Done | `backend/app/preprocessing.py`, 7 unit tests |
| CNN (3 convolutional layers) trained from scratch (50% baseline) | Done | `models/face_mask_detectors_v1_baseline.h5` |
| Fine-tuned final CNN (detector crops, lighting augmentation) | Done | `models/face_mask_detectors.h5`, `results/training_history/finetune_*` |
| Face localisation | Done | OpenCV ResNet-10 SSD, `backend/app/face_detection.py` |
| Multiple-face detection + bounding boxes | Done, tested on artificial group images and one real crowd photo (qualitative) | `results/evaluation/multiface*.json` |
| Whole-image classification (milestone 1 mode) | Done, retained | `POST /predict-image` |
| Live webcam + continuous prediction | Done; tested with a **fake** webcam only | `results/api_tests/frontend_e2e_100.json` |
| Speed optimisation | Done and measured | `results/evaluation/performance.json` |
| Lighting / robustness evaluation | Done (simulated conditions) | `results/evaluation/robustness*.json` |
| Frontend (Photo + Live webcam tabs) | Done, tested in Chromium | `documentation/figures/ui100_*.png` |
| Production configuration | Notes + Docker files **untested** (no Docker available) | `backend/Dockerfile`, `frontend/Dockerfile`, `docker-compose.yml` |

## 2. Dataset

Public dataset: https://github.com/chandrikadeb7/Face-Mask-Detection (`dataset/`, MIT license, commit `7e50074...`). 4095 files (2165 with_mask, 1930 without_mask), 0 corrupted, 103 exact duplicates removed, 3992 kept. Split 70/15/15 (seed 42, near-duplicates kept together; 0 cross-split duplicates): train 2792, validation 600, test 600.

Caveats: the dataset is mostly face crops with a few multi-person scenes; 215 `without_mask` files are named `augmented_image_*` and 552 `with_mask` files are named `... copy N`, so flipped or recoloured copies of one photo may lie in different splits and test scores may be slightly optimistic. There are **no face-box annotations**, so the face detector was evaluated by detection rate (share of single-face images with at least one face found) and on artificial group images, not by box accuracy.

## 3. Components

- **Face detector:** OpenCV ResNet-10 SSD (`models/face_detector/`, Caffe files from the dataset repository's `face_detector/` folder, which also ships OpenCV's sample model; **check the license terms before publishing**). Needs OpenCV 4.x: OpenCV 5 removed the Caffe loader, so `requirements.txt` pins `opencv-python-headless<5`. The 50% model gave identical scores (max difference 0.0) under OpenCV 5.0 and 4.11.
- **Classifier:** Conv(16,32,64) + BatchNorm + ReLU + MaxPool blocks, MaxPool, Flatten, Dropout 0.5, Dense 128, Dropout 0.3, Dense 1 sigmoid; 1,203,825 parameters. Output = P(without_mask).
- **Pipeline:** detect, crop with margin **0.4**, preprocess (200x200 RGB /255), classify all faces in one batch with a compiled `tf.function`.

## 4. Face detector comparison (600 validation images; share of images with at least one face found)

| Detector | All | with_mask | without_mask | Faces per image |
|---|---|---|---|---|
| Haar cascade (default parameters, not tuned) | 36.7% | 17.6% | 58.2% | 0.417 |
| ResNet-10 SSD (used) | 94.2% | 89.0% | 100.0% | 1.257 |

## 5. Crop margin (validation, accuracy on faces found)

First grid 0 to 0.4 ended at its edge (best = 0.4, still rising), so it was extended to 1.0 (first-grid file kept: `detection_validation_v1_first_margin_grid.json`).

| Margin | Baseline | Final model |
|---|---|---|
| 0.0 | 85.1% | 90.8% |
| 0.1 | 89.6% | 92.6% |
| 0.2 | 91.1% | 93.6% |
| 0.3 | 91.0% | 94.3% |
| 0.4 | 92.4% | 94.9% |
| 0.5 | 93.3% | 94.2% |
| 0.6 | 93.6% | 94.5% |
| 0.8 | 93.6% | 94.2% |
| 1.0 | 94.2% | 94.0% |

Baseline whole-image accuracy on the same images: 94.5%. The baseline needed margin 1.0 (a crop about three times the face size) to match whole-image accuracy, which breaks multi-face scenes (section 8). **Rule:** choose the best margin among those <= 0.5; for the final model that is 0.4 (94.87%).

## 6. Model improvement (fine-tuning)

Reasons (found on validation/test measurements before fine-tuning): tight detector crops gave the baseline 85.1% (margin 0), and lighting changes caused large drops (53.2% at 20% brightness). Method: same architecture, weights from the baseline, trained on 2792 training images using detector crops (whole image + three margin ranges, one random variant per image per epoch) with strong augmentation (exposure 0.35 to 1.5x, gamma, contrast, colour gain, side-lighting gradient, down/up-scaling, noise). Adam, lr 0.0003, batch 32, early stopping on validation loss (patience 3): 8 epochs run, best epoch 5, validation loss 0.2325 to 0.1737, about 11 minutes on one CPU core.

**Acceptance rule fixed before looking at test data:** replace the baseline only if on validation (1) accuracy with the detector at margin <= 0.5 beats the baseline's best and (2) whole-image accuracy drops by no more than 1 point. Result: 94.87% vs 93.27%, and 94.69% vs 94.51%: accepted.

**Disclosure:** the failure conditions (darkness etc.) were first observed on the *test* split with the baseline; the augmentation was then designed for them, and only one fine-tuning run was made (no tuning on test). Gains under these exact simulated conditions probably overstate real-life gains. Rotation, JPEG compression and blur are not in the augmentation.

## 7. Test-set results, whole images (600 images)

| | Baseline | Final |
|---|---|---|
| Accuracy | 94.67% | 94.67% |
| ROC-AUC | 0.9873 | 0.9870 |
| with_mask precision / recall / F1 | 0.950 / 0.950 / 0.950 | 0.921 / 0.984 / 0.951 |
| without_mask precision / recall / F1 | 0.943 / 0.943 / 0.943 | 0.981 / 0.904 / 0.941 |
| Masked judged unmasked / unmasked judged masked | 16 / 16 | 5 / 27 |

Validation accuracy of the final model: 94.83%. Approximate 95% interval for accuracy with n = 600: +-1.8 points. **The overall accuracy is unchanged but the error balance shifted:** the final model leans towards calling unmasked faces masked (27 of 282).

## 8. Detector pipeline and several faces

Single-face dataset images (test, 600 images, limited to 640 px):

| | Baseline, margin 1.0 | Baseline, margin 0.4 | Final, margin 0.4 |
|---|---|---|---|
| Images with a face found | 564 | 564 | 564 |
| Accuracy on faces found | 94.50% | 96.28% | 96.63% |
| Whole-image accuracy, same images | 94.33% | 94.33% | 94.50% |
| End to end (misses = errors) | 88.83% | 90.50% | 90.83% |

On test the final model beats the baseline at the same margin by only 0.35% (about two images); the +2 point gain seen on validation was **not** reproduced. Faces found: masked 89.0%, unmasked 99.7%.

Artificial group images (150 images of 2, 3 or 4 test faces side by side on a plain background, 450 faces; a face counts as found if a detection centre lies inside its rectangle; synthetic and easy, so optimistic):

| | Baseline, margin 1.0 | Baseline, margin 0.4 | Final, margin 0.4 |
|---|---|---|---|
| Faces found | 78.4% | 78.4% | 78.4% |
| Accuracy on faces found | 66.6% | 93.5% | 94.9% |
| End to end | 52.2% | 73.3% | 74.4% |
| False detections per image | 0.0 | 0.0 | 0.0 |

Real crowd photo (`dataset/raw/with_mask/with_mask376.jpg`, qualitative, no ground truth, `results/samples/real_photo_example_1.png`): 8 faces found; several masked faces were missed and one masked face was labelled "Without Mask" (61%).

Aspect ratio: the detector resizes every image to a square, so very wide images lose faces (a row of 4 unmasked faces at 4:1 gave 3 detections, the same faces in a 2x2 grid gave 4). Masked faces are the larger weakness (4 masked faces in a 2x2 grid gave only 2 detections).

## 9. Lighting and image quality (simulated; 600 test images; original 640 px limit)

| Condition | Baseline whole | Final whole | Baseline end to end | Final end to end |
|---|---|---|---|---|
| original | 94.5% | 94.7% | 88.8% | 90.8% |
| dark_x0.4 | 85.5% | 93.7% | 75.8% | 85.8% |
| very_dark_x0.2 | 53.2% | 92.7% | 27.7% | 60.7% |
| bright_x1.8 | 82.7% | 79.7% | 69.8% | 71.5% |
| low_contrast | 91.7% | 92.2% | 78.2% | 80.8% |
| backlit_gradient | 92.0% | 95.2% | 85.0% | 87.5% |
| colour_cast_warm | 85.3% | 89.3% | 79.5% | 84.5% |
| blur_sigma3 | 91.5% | 92.5% | 75.0% | 77.8% |
| noise_sigma20 | 94.0% | 93.2% | 80.2% | 81.0% |
| jpeg_quality15 | 94.5% | 94.2% | 86.0% | 88.5% |
| low_resolution_40px | 91.7% | 93.0% | 78.2% | 79.5% |
| rotation_pm15deg | 93.7% | 93.8% | 85.8% | 87.0% |
| **Average** | 87.5% | 92.0% | 75.8% | 81.3% |

"End to end" = detector + crop + classifier with a missed face counted as an error (baseline with its best margin 1.0, final with 0.4). The final model is much better in the dark and with colour casts, slightly worse when over-exposed (x1.8), with noise and with heavy JPEG compression. In very dark images the detector itself finds only 66% of faces. These are simulations on dataset photos, not photographs taken in those conditions.

## 10. Speed (one CPU core; valid only for this machine)

CNN inference per call (median):

| Faces in batch | model.predict | Compiled tf.function |
|---|---|---|
| 1 | 56.9 ms | 4.2 ms |
| 4 | 106.8 ms | 13.9 ms |
| 8 | 116.0 ms | 28.7 ms |

Whole pipeline per 960x540 image (median):

| Scene | Faces found | Before | After |
|---|---|---|---|
| 1 face 960x540 | 1 | 89.1 ms | 35.3 ms |
| 3 faces 960x540 | 2 | 83.4 ms | 39.6 ms |
| 4 faces 960x540 | 4 | 131.2 ms | 47.2 ms |
| crowd 960x540 | 8 | 127.8 ms | 62.3 ms |

Face detector alone: 31.8 ms (640x360). `POST /detect-faces` for a 640x360 JPEG frame (17.7 KB): 41.9 ms (in-process, no real network). In the browser test, where the browser, fake camera, frontend and backend shared one core, the webcam round trip was **1081 ms** at 1.6 updates/s, so speed on a normal computer is unmeasured. TensorFlow Lite / ONNX conversion was considered and not done.

## 11. Verification

| Check | Result |
|---|---|
| `pytest` | **29 passed** (7 preprocessing, 11 whole-image API, 11 detection/pipeline/API) |
| Live HTTP check, 25 test images per class | whole-image mode 24/25 and 25/25 correct; face mode found a face in 22/25 and 25/25, classified correctly 22/22 and 24/25; error cases 415/422/413 as expected; CORS ok |
| Frontend `tsc` + `next build` | pass |
| Browser (Chromium, fake webcam video of a 3-face scene) | status badge; photo with 1 face; photo with 3 faces (2 mask, 1 no mask, 3 boxes); whole-image mode; wrong-type and corrupt-file errors; webcam showed 3 faces (2/1) with 3 boxes; stop releases the camera; switching tabs does not start it; "no camera" message; backend killed during webcam gives "Stopped after repeated failures" and offline badge; no horizontal scroll at 390 px |

**Not verified (do locally):** a real webcam and real-camera speed; Windows 11; Python versions other than 3.12; browsers other than Chromium; photographs taken in real different lighting; real group photos with measured box accuracy; the Docker files; `npm audit`; anything over HTTPS.

## 12. Limitations

1. Masked faces are found less reliably than unmasked ones (89.0% vs 99.7% of test images; recall on artificial group images 78.4%). A masked person can be missed; a missing box does not mean no person.
2. The final model leans towards "with mask" (27 unmasked test faces judged masked).
3. Very dark, over-exposed, noisy or tiny faces are handled poorly; very wide images lose faces.
4. Head coverings and unusual masks cause confident mistakes (examples from the 50% phase: a green head-scarf judged masked at 99.7%).
5. Real-world accuracy is unknown; the dataset has pre-augmented images; lighting tests are simulations; the test set has 600 images.
6. No tracking between frames, so labels can flicker. Only two classes.
7. Model files for the face detector come from OpenCV's samples; check their license.
8. Privacy: faces are personal data; frames are processed in memory by the backend and not stored, but the system should be used only with consent and never as the sole basis of decisions about people.
