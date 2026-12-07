# Demonstration Guide: complete project (about 15 minutes)

All expected outputs below come from real runs of this project (final model). Rehearse on the demo computer first. **The live webcam has only been tested with a fake camera video, so test your real webcam beforehand** and keep the Photo tab as your fallback.

## 0. Before the class

1. Backend: `cd backend`, then `python -m uvicorn app.main:app --port 8000`. Open http://localhost:8000/health: `"status": "ok"`, `"model_loaded": true`, `"face_detector_loaded": true`.
2. Frontend: `cd frontend`, then `npm run dev` (or `npm run build` then `npm start`). Open http://localhost:3000. The badge should say **Backend online · model and face detector loaded**.
3. Allow camera access when the browser asks (it works on `http://localhost`). Close other programs that use the camera.
4. Have these ready (all paths inside the project folder):

| Use | File (under `dataset/processed/test/`) | Expected result in Photo tab, "Whole image only" mode |
|---|---|---|
| Mask, easy | `with_mask/0_0_22 copy.jpg` | With Mask, 95.8% |
| No mask, easy | `without_mask/0_0_chenyao_0027.jpg` | Without Mask, 83.5% |
| Honest failure | `without_mask/356.jpg` | With Mask, 99.9% |
| Honest failure | `without_mask/283.jpg` | With Mask, 99.9% |

Group scene (3 faces: two masked, one unmasked): `results/samples/fake_camera_scene.png`. Expected in "Find faces" mode: **3 faces, 2 with mask, 1 without mask**, with boxes. Real crowd photo: `dataset/raw/with_mask/with_mask376.jpg`. Expected: about 8 faces found, many masked faces missed, one wrong label.

## 1. Sequence

| Min | What you do | What you say |
|---|---|---|
| 0:00 | Show the folder tree and `documentation/figures/diagram100_architecture.png` | "A face detector finds faces, the CNN we trained classifies each face, the web page shows boxes and counts." |
| 2:00 | Show the dataset sample figure and `results/evaluation/dataset_report.json` | "4,095 public images, 0 corrupted, 103 duplicates removed, split with a leakage check." |
| 3:30 | Show `training/finetune.py` header and `results/training_history/finetune_curves.png` | "First model 94.7%. It was weak on tight face crops and in the dark, so we fine-tuned it on detector crops with lighting augmentation. We fixed the acceptance rule before looking at test data." |
| 5:00 | Show `chart_robustness.png` | "Dark images: from 53% to 93% at 20% brightness. Over-exposed images got slightly worse. These are simulations, not real photos in those conditions." |
| 6:00 | Show `chart_detectors.png` | "Haar finds 17.6% of masked faces, our detector 89%. Masked faces are still the weak point." |
| 7:00 | Browser, Photo tab, "Whole image only", classify the easy mask and no-mask images | "This is the first milestone mode." |
| 8:30 | Switch to "Find faces", upload `fake_camera_scene.png` | "Three faces, each with its own box, label and confidence, plus the counts." |
| 9:30 | Move the threshold slider and press the button again | "Lower threshold finds more faces but may add false ones." |
| 10:00 | Upload the crowd photo | "Here you can see the limits: many masked faces are not found, and one label is wrong." |
| 11:00 | Live webcam tab, Start camera (show yourself with and without a mask, or a classmate) | "Frames are sent several times per second; counters update live. The camera stops when we press Stop." |
| 13:00 | Select a `.txt` file; then stop the backend while the camera runs | "Errors are explained; after five failed requests the camera stops and says why." |
| 14:00 | Show the limitations slide (Chapter 9) | "Real-world accuracy is not measured yet; masked faces are found less often; the model leans towards 'with mask'." |

## 2. Likely questions and honest answers

**What is new compared with 50%?** Face detection, several faces with bounding boxes, a live webcam mode, a faster model call, a fine-tuned model, and tests under different lighting.

**Why did you fine-tune?** Because we measured two problems: the first model needed a huge crop margin (which breaks group photos) and it collapsed in dark images. Same network, new training data and augmentation.

**Is the new model better?** Overall accuracy on the dataset test images is unchanged (94.67%). It is much better in dark and tinted images, slightly worse when over-exposed. On clean images the gain was small. It also makes more mistakes of the kind "unmasked judged masked" (27 of 282).

**Is the lighting test real?** No. We changed dataset photos with software (darken, brighten, noise...). The weak conditions were first seen on the test set and the augmentation was designed for them, so real gains are probably smaller.

**Why not train your own face detector?** The dataset has no face boxes. We compared two existing detectors and used OpenCV's SSD one. Its weakness on masked faces is the main limitation.

**How fast is it?** On one CPU core the whole analysis of an image took 35 to 62 ms in our benchmark, versus 83 to 131 ms before optimisation. In the browser test on the same single core the round trip was about 1 second because everything shared that core. We have not measured on our own laptops.

**Does the webcam send my video somewhere?** Only to the backend you run on your own computer. Frames are processed in memory and not stored.

**What is a 'confidence'?** The probability of the predicted class from the network. Higher is usually more reliable, but some mistakes have confidence above 99%.

**Does it work in the dark?** The classifier is better now, but the face detector finds only about two thirds of faces at 20% brightness.

**Can it detect a mask worn under the nose?** No. Only 'with mask' and 'without mask'.

**What did you not test?** A real webcam, Windows, real photos in different lighting, real group photos with measured box accuracy, and the Docker files.
