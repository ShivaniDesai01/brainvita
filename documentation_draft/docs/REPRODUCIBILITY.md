# Reproducibility and artifact inventory

This guide is for the existing BrainVita project. The documentation archive does not contain the trained model, dataset, original training code or experimental outputs. A fresh clone will not run inference unless the required version-matched, legally shareable artifacts and environment are available locally. Do not claim successful reproduction on another machine until tested.

## Verified development environment

- WSL/Ubuntu on the author's Windows laptop; Python 3.12.x (exact patch version to record below)
- NVIDIA GeForce RTX 5080 Laptop GPU
- TensorFlow 2.22.0, OpenCV 5.1.0
- Python packages used include TensorFlow, NumPy, pandas, Pillow, scikit-learn, Matplotlib and threadpoolctl; the web application itself uses standard-library HTTP and SQLite on top of the backend.
- Runtime enforces the exact TensorFlow and OpenCV version, GPU availability, float32, operation determinism and batch size 1.

Capture actual environment details from the existing virtual environment (not estimated dependency pins):

```bash
cd ~/brainvita
source .venv/bin/activate
python --version
python -m pip freeze > requirements-lock.local.txt
nvidia-smi
```

Review dependency captures for local editable paths, personal identifiers, private index URLs and credentials before publishing a sanitized dependency manifest. Do not upgrade packages just to match an arbitrary requirements file. The current pinned CUDA/GPU stack is environment-specific; no CPU or alternative hardware equivalence was established.

## Minimum local runtime artifacts

All paths below are relative to the existing project root. Keep the root-level scripts and referenced result directories in their exact locations. This inventory is based on backend source inspection; actual laptop inventory and hashes must still be checked.

```text
brainvita/
├── preprocessing.py
├── evaluate_locked_test.py
├── explain_locked_model.py
├── brainvita_backend.py
├── brainvita_web.py
├── test_brainvita_web.py
├── brainvita_web/
│   ├── index.html
│   ├── style.css
│   └── app.js
└── results/
    ├── corrective_cnn/E1_Resolution/best_model.keras
    ├── deployment_calibration/E1_Resolution/calibration_inference.py
    └── deployment_final/E1_Resolution/
        ├── final_inference_configuration.json
        ├── final_robustness_metrics.csv
        └── lock_verification.json
```

The backend dynamically imports hash-verified copies of the held-out and explainability utilities (without running their main routines). Do not move or edit those scripts, preprocessing, the helper, model or lock without consciously creating a new research version. Loading the real web app does not need the Training/Validation/Testing image folders; backend smoke replay does need validation files and reference artifacts, including the calibration predictions and reconstruction metadata used by those utilities.

### Expected integrity values

```text
c615432731eacefb093186c56bdb77e15f9422ed711b33b87366015e4a22f4d4  results/corrective_cnn/E1_Resolution/best_model.keras
57250a3c55b528f9364a8fbd4160da9510e50106d92c226f562abae14b5fa8c1  results/deployment_final/E1_Resolution/final_inference_configuration.json
fd276718b14221de781cb51283dc528006598eae46e26a906637342cc33e7743  preprocessing.py
2fcad96f35f94237e90a6e2263501959386d6f93239154a2d9f6f20ba62ae851  results/deployment_calibration/E1_Resolution/calibration_inference.py
098c13276160021c0e9c43e8ef91d90a28dd846bf5f014593bac48ed95c50aa8  evaluate_locked_test.py
33250d086d7540508c98692c70fda6ab8dbbddff3761c4c1cee4c1ed5c4523bb  explain_locked_model.py
```

The configuration itself holds integrity values for final robustness metrics and the lock-verification report. The backend verifies these too. If anything fails, investigate the discrepancy, preserve the original artifact, and do not change expected hashes to make a check pass.

## Safe checks and launch

From the existing project root:

```bash
python -u brainvita_web.py --self-test
python -u brainvita_backend.py --input-tests
python -u brainvita_backend.py --smoke-test
python -u brainvita_web.py
```

The first two checks use synthetic fixtures; the backend smoke test uses predetermined Validation images, not Testing. The server binds to loopback on port 8765. To stop it, press Ctrl+C. Live UI tests use reconstructed Validation images only. Keep records pseudonymous and delete demo metadata after use. The records database is unencrypted local SQLite, not an electronic medical records system.

If GPU/runtime loading fails, check the original environment, configuration, files and versions. Do not force CPU fallback, disable determinism or replace locked model weights in the reported version.

## Research pipeline (historical, not automatic setup)

Keep the actual scripts, logs, configuration JSON files, metric CSVs, plots and manifests for every stage. Record script filenames before publication. The following names were confirmed in the prior project logs/source; older dataset scripts and dependencies should be inventoried on the laptop.

| Stage | Known scripts or outputs |
|---|---|
| Dataset reconstruction | build_reconstructed_dataset.py, reconstructed dataset audit, final_dataset_manifest.csv |
| Controlled training | preprocessing.py, train_controlled_cnn.py |
| Controlled perturbations | cnn_robustness_audit.py |
| Acquisition audit | acquisition_screening.py, statistical_vulnerability.py, p2_vulnerability.py, visual_review.py |
| Augmentation study | acquisition_augmentation_v1.py, acquisition_augmentation_v2.py, augmentation_visual_audit.py, augmentation_quantitative_audit.py |
| Corrective training | train_corrective_cnn.py, audit_corrective_predictions.py, audit_combined.py |
| Corrective perturbations and paired statistics | corrective_robustness_audit.py, verify_validation_groups.py, paired_analysis.py |
| Batch-1 replay | verify_single_image_inference.py |
| Calibration | calibration_analysis.py, calibration_inference.py |
| Calibrated robustness | verify_calibrated_robustness.py |
| Immutable lock | lock_final_configuration.py |
| Frozen one-time held-out evaluation | evaluate_locked_test.py |
| Validation Grad-CAM | explain_locked_model.py |
| Deployment | brainvita_backend.py, brainvita_web.py, test_brainvita_web.py, brainvita_web/ |

The training and lock scripts may write existing output directories or reject an existing lock. They must not be run indiscriminately against the frozen project. The reported held-out score has already been computed. Do not rerun held-out evaluation for optimization or change model selection in response to the held-out results. A new experiment requires separate artifacts, a fresh appropriate evaluation design and its own identifiers.

## Packing for publication

Separate source and reviewed aggregate results from private artifacts. Use a staging directory or local branch rather than deleting or moving working project files. A public repository should state whether inference assets are supplied; do not advertise one-command execution without those assets and compatible environment. If authorized, provide model artifacts via an appropriate separate release mechanism with verified hashes and instructions. Current weights, datasets and run-path metadata are intentionally not bundled here.
