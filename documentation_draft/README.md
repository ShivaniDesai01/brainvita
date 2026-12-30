# BrainVita
### Robustness-aware brain MRI image classification research prototype

BrainVita is an independent educational machine learning project by **Shivani Desai**. It investigates the reliability of a four-class CNN on a public brain tumor image dataset, from dataset reconstruction and controlled experiments to locked, calibrated single-image inference and a local web application.

> **Research use only.** BrainVita is not a diagnostic medical device, cannot determine malignancy, and cannot establish the absence of disease. Its outputs are image-level model estimates, not patient-level risks.

## Results at a glance

The final model was selected and its inference configuration locked before the one-time internal held-out evaluation. Metrics are image-level; uncertainty was estimated by class-stratified bootstrapping of candidate duplicate groups (10,000 resamples).

| Held-out metric | Estimate | Group-aware 95% CI |
|---|---:|---:|
| Binary accuracy | 95.89% | 94.42–97.21% |
| Sensitivity | 98.76% | 97.93–99.45% |
| Specificity | 87.50% | 81.85–92.22% |
| Binary balanced accuracy | 93.13% | 90.30–95.52% |
| Thresholded four-class accuracy | 90.86% | 88.87–92.73% |
| Thresholded four-class balanced accuracy | 90.68% | 88.63–92.58% |
| Binary ROC-AUC | 0.992835 | 0.987672–0.996667 |

Evaluation set: **974 images, 861 candidate groups**, with 717 true positives, 217 true negatives, 9 false negatives and 31 false positives. Candidate groups are not verified patients. These results are not external or prospective clinical evaluation.

## Research workflow

1. Audit exact and perceptual duplicate candidates, source-image metadata and possible acquisition shortcuts.
2. Reconstruct training, validation and held-out partitions using candidate-group-aware allocation.
3. Compare resize-only, percentile normalization and CLAHE preprocessing in controlled EfficientNetB0 experiments.
4. Audit model behavior under 11 synthetic perturbations plus a clean baseline.
5. Train resolution-, intensity- and combined-augmentation variants while keeping the base training protocol controlled.
6. Compare paired predictions at the candidate-group level and select E1_Resolution.
7. Verify batch-size effects, calibrate scores and assess candidate decision thresholds under perturbations.
8. Freeze the model, preprocessing, calibration and decision policy. Evaluate the held-out partition without subsequent tuning.
9. Audit Grad-CAM, implement a verified backend and integrate a local three-page web interface.

## Dataset

Source: [Brain Tumor MRI Data (Kaggle, tombackert)](https://www.kaggle.com/datasets/tombackert/brain-tumor-mri-data/data) (source URL supplied by the author).
The original dataset contained 7,200 images. The reconstructed dataset contained 6,503 eligible images across 3,975 candidate duplicate groups.

| Class | Training | Validation | Held-out Testing |
|---|---:|---:|---:|
| Glioma | 1,181 | 253 | 253 |
| Meningioma | 991 | 213 | 212 |
| No tumor | 1,159 | 249 | 248 |
| Pituitary | 1,221 | 262 | 261 |
| **Total** | **4,552** | **977** | **974** |

The audit found no cross-partition exact hash overlap or identified perceptual candidate overlap after reconstruction. This does not establish patient independence: patient IDs, study provenance and acquisition modality were not reliably verified. Dataset redistribution and model-weight publication permissions must be checked before sharing artifacts; raw images are not included in this documentation package.

## Inference architecture

```mermaid
flowchart LR
  A[Encoded JPEG or PNG] --> B[Input validation]
  B --> C[Grayscale P2 normalization]
  C --> D[224 x 224 x 3 float32]
  D --> E[Locked EfficientNetB0 E1]
  E --> F[Hierarchical calibration]
  F --> G[Binary-first decision]
  E --> H[Optional Grad-CAM]
  G --> I[Local web application]
  H --> I
  I --> J[Optional result metadata in SQLite]
```

The calibrated tumor threshold is **0.3175007413894537**, equivalent to the original raw operating threshold of 0.5 under locked monotonic calibration. If tumor-positive, the selected class is the highest conditional tumor-subtype score; otherwise the result is no tumor. This is not necessarily the same as four-class argmax.

## Launch the existing local application

Use the existing verified WSL/Ubuntu project and compatible GPU environment. This documentation package is not a standalone trained-model distribution.

```bash
cd ~/brainvita
source .venv/bin/activate
python -u brainvita_web.py --self-test
python -u brainvita_web.py 2>&1 | tee brainvita_web.log
```

Open http://127.0.0.1:8765/ after the server announces readiness. The self-test uses a synthetic engine and temporary database; the real command loads the hash-verified trained model.

The app supports JPEG/PNG upload, model scores, optional coarse Grad-CAM and explicit saving of pseudonymous result metadata to local SQLite. Images and heatmaps are not saved by the records feature. Do not enter identifying patient information or expose this development server publicly. Input validation does not verify that an image is an MRI or clinically suitable.

## Project status

- Dataset engineering, controlled training, robustness studies, calibration, locked held-out evaluation, explanation audit, backend and local UI implemented.
- Synthetic web/API tests passed; main real-app workflow manually verified on the author's laptop.
- Live narrow-screen and unsupported non-image format checks remain unconfirmed; the backend tested unsupported formats and the live app correctly rejected a transparent PNG.
- No external validation, multi-seed confirmation, prospective evaluation, clinical approval or production security certification is claimed.

## Documentation

- [Model card](docs/MODEL_CARD.md)
- [Evaluation and application verification](docs/VALIDATION_REPORT.md)
- [Reproducibility and artifact inventory](docs/REPRODUCIBILITY.md)
- [Publication checklist](docs/PUBLICATION_CHECKLIST.md)

This draft reflects the reported experimental logs through December 28, 2026. Validate the local artifact inventory and dependency versions before making a public release.
