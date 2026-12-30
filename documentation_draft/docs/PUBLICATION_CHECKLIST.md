# Publication checklist

Before making a GitHub repository public, complete these checks. Publishing is a separate action; this documentation draft has not been published or pushed.

## Verify and preserve
- [ ] Capture the actual dependency versions and GPU/OS/Python environment, then review for private paths/tokens.
- [ ] Verify the model, preprocessing and lock hashes against the reproducibility guide.
- [ ] Inventory the final source tree and research artifacts; identify any missing or renamed files.
- [ ] Archive all locked artifacts and reports privately. Do not regenerate the lock.
- [ ] Complete live narrow-width, PDF/plain-text rejection, drag/drop and paste checks. Record actual outcomes.
- [ ] Optional: replay the same misclassified meningioma example to establish displayed repeatability; do not use it for training/threshold changes.

## Review the public material
- [ ] Confirm dataset license, attribution and any upstream restrictions, including whether distributions of images and model weights are authorized. The dataset URL is known, but license conditions have not been verified in this draft.
- [ ] Exclude raw/reconstructed datasets, saved records, personal data, model weights until permission is established, credentials and local virtual environments.
- [ ] Review all manifests, logs, configuration files, environment captures, paths, per-image predictions and screenshots for sensitive content. Prefer reviewed aggregate tables and sanitized plots.
- [ ] Explicitly distinguish candidate-group-aware validation from patient-level evaluation and internal metrics from external/clinical validation.
- [ ] Keep known limitations, errors, robustness tradeoffs and the candidate-threshold rejection visible.
- [ ] Decide the source-code license for the author's own code; do not apply it to third-party datasets or weights by assumption.
- [ ] Review repository contents and explicit Git staging list before commit or push. A .gitignore does not remove files already tracked.
- [ ] Publish only after the author approves the final contents.

## Suggested resume bullet (after publication)
Developed BrainVita, a robustness-aware EfficientNetB0 MRI image classification research prototype with candidate-group-aware dataset reconstruction, acquisition augmentation, grouped paired robustness analysis, calibrated batch-1 inference, Grad-CAM and a local web interface; achieved 95.89% binary accuracy and 90.86% thresholded four-class accuracy on 974 internal held-out images.

These are image-level task metrics, not evidence of clinical effectiveness.
