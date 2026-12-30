# Model card — BrainVita E1_Resolution

**Author:** Shivani Desai  
**Project:** BrainVita, independent educational AI/ML study  
**Model identifier:** E1_Resolution (EfficientNetB0, selected fine-tuning stage)  
**Status:** Locked for internal research evaluation  
**Documentation snapshot:** 2026-12-28

## Intended use and boundaries

Explore image-level classification of the four dataset labels: glioma, meningioma, no tumor and pituitary. Intended for educational demonstrations, reproducibility review, acquisition-shift research and model failure analysis. Not for clinical decision-making, triage, diagnosis, prognosis, screening patients, or malignancy classification. A no-tumor prediction cannot rule out disease.

The model accepts individual 2D image files, not volumetric scans or complete examination series. The backend does not verify modality, anatomy, acquisition protocol, clinical adequacy or out-of-distribution status. Input bounds are engineering constraints, not clinical quality criteria. Scores are model estimates; they are not patient-level probabilities.

## Model and inference protocol

| Component | Locked specification |
|---|---|
| Architecture | EfficientNetB0 backbone; global average pooling, dropout, dense classification head |
| Training regime | Frozen backbone followed by partial fine-tuning; selected stage = finetune |
| Selected experiment | E1_Resolution, V2 acquisition augmentation |
| Preprocessing | P2_Normalization: aspect-ratio preserving resize to 224×224 with zero padding, 1st/99th percentile nonzero-pixel intensity normalization, grayscale replicated into 3 channels |
| Input | 224×224×3 float32, pixel range 0–255 |
| Class order | glioma, meningioma, notumor, pituitary |
| Inference batch size | 1 |
| Precision | float32 |
| Seed | 42 |
| TensorFlow / OpenCV | 2.22.0 / 5.1.0 |
| Determinism | Enabled; JIT compilation disabled |
| Calibration | Hierarchical Platt scaling and conditional subtype temperature scaling |
| Raw tumor threshold | 0.5 |
| Calibrated tumor threshold | 0.3175007413894537 |

The E1 augmentation experiment randomly modified acquisition-related properties during training only: resolution, blur, noise and JPEG compression. V2 applied more conservative resolution and blur settings to low-source-resolution images. Validation and Testing were not augmented in clean evaluation. Training used batch size 16, seed 42, Adam, head learning rate 0.001, fine-tuning learning rate 0.00001, maximum 15 head and 20 fine-tuning epochs, dropout 0.3 and 30 layers eligible for unfreezing while batch-normalization layers were frozen. E1 completed 15 head and 18 fine-tuning epochs. Model selection used validation multiclass balanced accuracy. Consult exact scripts and configurations for complete schedules and augmentation implementation.

## Calibration and decision policy

Normalize the raw softmax vector in float64. Let q be the sum of the three tumor-class probabilities. For numerical stability the logit input is clipped as in the locked helper.

- Calibrated tumor score = sigmoid(0.604804286674345 × logit(q) − 0.765281287358697).
- Conditional subtype probabilities use temperature 1.1694487900147716 on the three tumor-class probabilities normalized within the tumor classes.
- No-tumor calibrated probability = 1 − calibrated tumor score; each calibrated tumor-class probability = calibrated tumor score × its conditional subtype probability.
- Binary decision: tumor if the calibrated tumor score is at least the locked threshold. If tumor-positive, choose the highest conditional tumor-subtype probability; otherwise choose no tumor.

The clean-optimized candidate threshold (raw 0.6695659309726117; calibrated 0.4162577435084045) was rejected after the batch-1 validation robustness audit. It added 21 false-negative image-condition events across 8 distinct tumor images while avoiding 23 false-positive image-condition events. The original raw threshold was restored; the calibration itself was retained. Replaying the final policy across all 11,724 validation image-condition evaluations produced zero binary or thresholded-class mismatches against the original policy.

The calibration fit used 977 validation images after exploratory five-fold candidate-group-aware out-of-fold comparison; validation had already informed model training and selection. It was not an independent validation cohort. The final held-out set was not used for calibration fitting or threshold selection.

## Data provenance and evaluation

Source: https://www.kaggle.com/datasets/tombackert/brain-tumor-mri-data/data

- Original: 7,200 images; initial file-hash deduplication removed 322 copies.
- Reconstructed: 6,503 eligible images and 3,975 candidate groups.
- Train / Validation / Testing: 4,552 / 977 / 974 images.
- Validation: 863 candidate groups. Testing: 861 candidate groups.
- Reconstructed group and exact-file-hash partition checks reported zero overlap. Group IDs are similarity-based candidates, not verified patient identifiers.
- Dataset labels and source-image modality were not independently clinically verified. Verify the original dataset terms before distribution.

### Locked held-out results

974 images (726 tumor-positive labels; 248 no-tumor labels). Binary confusion matrix:

| Dataset label | Predicted tumor | Predicted no tumor |
|---|---:|---:|
| Tumor | 717 | 9 |
| No tumor | 31 | 217 |

| Metric | Estimate | Group-aware 95% CI (10,000 class-stratified resamples) |
|---|---:|---:|
| Sensitivity | 0.987603 | 0.979281–0.994505 |
| Specificity | 0.875000 | 0.818510–0.922179 |
| Binary accuracy | 0.958932 | 0.944162–0.972050 |
| Binary balanced accuracy | 0.931302 | 0.902955–0.955189 |
| Binary macro F1 | 0.944237 | 0.922291–0.962920 |
| Thresholded four-class accuracy | 0.908624 | 0.888660–0.927346 |
| Thresholded four-class BA | 0.906812 | 0.886304–0.925755 |
| Thresholded four-class macro F1 | 0.906047 | 0.885545–0.925037 |
| Binary ROC-AUC | 0.992835 | 0.987672–0.996667 |
| Calibrated binary Brier score | 0.026923 | 0.019329–0.035375 |
| Calibrated binary log loss | 0.091207 | 0.066595–0.119250 |

Binary precision: 0.958556; negative predictive value: 0.960177. Raw four-class argmax BA: 0.913868 (different decision rule; not the app's four-class BA). Raw vs calibrated binary Brier: 0.031359 vs 0.026923; raw vs calibrated binary ECE: 0.027649 vs 0.008741. Raw-vs-locked binary and thresholded-class decision mismatches: 0 / 0.

Confidence intervals describe uncertainty conditional on reconstructed data/groups and frozen model, not patient-level performance, external generalization or variation across training seeds.

## Robustness and failure modes

- On validation, 11 synthetic corruption conditions assessed blur, brightness, contrast, noise, resize, JPEG compression, border masking and combined changes. Under the final batch-1 policy, worst perturbed sensitivity was 99.0385%, worst perturbed FN count was 7; 9 distinct tumor-labeled images were missed at least once across clean and perturbed conditions (64 FN events). Events are not unique images.
- Acquisition analysis found resolution and intensity features differed substantially across classes. In the combined low-resolution/extreme-intensity validation subgroup, E1 detected 5 of 7 tumor-labeled images (71.43%). Very small denominators and class-composition differences limit inference. Augmentation improved some corruption results but did not resolve persistent clean subgroup failures.
- One manually uploaded meningioma-labeled image (Te-me_3.jpg) was predicted as glioma (94.73% tumor score, 65.50% glioma score); this is a subtype error rather than a binary miss. Its reconstructed partition membership was not confirmed. Manual examples are not performance estimates.
- Batch-1 and batch-16 validation probabilities differed (maximum absolute difference approximately 0.00450; zero changes in the historical binary and argmax decisions). The final application uses batch-1 only. Do not substitute batched inference without new verification.
- No verified acquisition-domain, patient-demographic or scanner-specific subgroup claims are made. No external, prospective or multi-seed evaluation was completed in the reported project.
- Dataset shortcuts, near-duplicate false matches/missed matches, image labeling noise and domain shift remain possible.

## Explainability

Optional positive Grad-CAM maps use EfficientNetB0's 7×7 top_activation feature map. Targets are tumor-vs-no-tumor logit margin, its negative, and selected subtype-vs-other-tumor logit margin where applicable. Positive maps are independently normalized and projected onto the model input. They are not calibrated probability maps, segmentations, verified tumor locations, causal explanations, or proof of clinical correctness.

The validation-only 26-case audit reported zero graph-decision mismatches, zero maximum gradient-graph probability difference, maximum replay difference 8.5259e-9, and nonzero tumor maps on 26/26 cases, no-tumor maps on 24/26 and applicable subtype maps on 18/18. Selected cases were descriptive, not representative performance evidence.

## Integrity identifiers

- Model SHA-256: c615432731eacefb093186c56bdb77e15f9422ed711b33b87366015e4a22f4d4
- Locked configuration SHA-256: 57250a3c55b528f9364a8fbd4160da9510e50106d92c226f562abae14b5fa8c1
- Preprocessing SHA-256: fd276718b14221de781cb51283dc528006598eae46e26a906637342cc33e7743

The application fails closed on specified file/configuration or runtime discrepancies. Preserve artifact bytes unchanged; do not regenerate the lock to bypass verification.
