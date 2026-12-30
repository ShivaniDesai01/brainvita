# Evaluation and application verification

**Scope:** BrainVita E1_Resolution research prototype.  
**Evidence:** Existing reported local experiment logs, saved calibration/paired-analysis tables, and author-reported browser tests through 2026-12-28. No new dataset inference or files from the Testing partition were accessed to prepare this document.

## Dataset and experimental controls

| Check | Reported result |
|---|---|
| Reconstructed images | 6,503 |
| Candidate groups | 3,975 |
| Partition counts | Training 4,552; Validation 977; Testing 974 |
| Missing/unexpected files, hash mismatches, split/label mismatches in reconstruction audit | 0 reported |
| Cross-partition exact/perceptual candidate overlap after reconstruction | 0 reported |
| Validation groups | 863 |
| Testing groups | 861 |

Group independence is defined for the generated candidate groups; patient-level independence was not demonstrated.

## Corrective augmentation study

The E0 baseline used P2 preprocessing without acquisition augmentation. E1 used acquisition/resolution augmentation; E2 intensity augmentation; E3 both. The same validation paths and per-condition model inputs were used for comparison. The full historical corrective audit generated 48 prediction CSVs (4 models × 12 conditions) with matching per-condition input SHA-256 values across models and zero baseline probability-tolerance violations or class mismatches after the original-batch replay correction.

| Variant | Clean multiclass BA | Mean perturbed multiclass BA | Worst perturbed multiclass BA | Worst perturbed FN | Mean flip rate |
|---|---:|---:|---:|---:|---:|
| E0 | 94.00% | 92.46% | 90.27% | 11 | 3.57% |
| E1 | 93.77% | 93.23% | 92.26% | 7 | 2.59% |
| E2 | 94.07% | 92.85% | 90.68% | 11 | 3.27% |
| E3 | 93.70% | 93.27% | 92.72% | 8 | 2.54% |

These are historical validation audit metrics before final single-image calibration, not held-out results. E3 had slightly higher mean perturbed multiclass BA and the lowest mean flip rate; E1 had the lowest worst perturbed false-negative count and the fewest worst new false negatives (2, versus 7/7/3 for E0/E2/E3). E1 was selected as the preferred robustness/sensitivity tradeoff; it was not best on every metric.

Paired candidate-group permutation analysis used 36 planned tests, Holm multiplicity adjustment at alpha 0.05 and up to 1,000,000 Monte Carlo permutations where exact enumeration was not used. In the E1 versus E0 comparison:

| Metric | Difference E1 − E0 (percentage points) | Holm-adjusted p |
|---|---:|---:|
| Mean perturbed multiclass BA | +0.7685 | 0.04661 |
| Mean flip rate | −0.9863 | 0.001404 |
| Clean multiclass BA | −0.2261 | 1.0 |
| Worst perturbed sensitivity | +0.5495 | 1.0 |

The first two differences met the multiplicity-adjusted threshold; the last two did not. Results are conditional on these trained models, validation set, fixed corruption rules, and candidate-group exchangeability assumptions. They do not establish superiority across future model trainings or datasets.

## Acquisition subgroup limitation

The training-only acquisition audit identified a strong association between dataset class and image dimensions/intensity. On clean Validation, E1 retained 3 false negatives in 22 tumor-labeled images with longest dimension ≤256 pixels (sensitivity 86.36%); in the simultaneous low-resolution and extreme-intensity subgroup, 2 of 7 tumor-labeled images were missed. These small subgroups are descriptive and potentially confounded by class mix. Do not claim that augmentation eliminated acquisition shortcuts or that the model is safe across scanner types.

## Batch-size, calibration and lock

- Historical full validation reference replay at the original batch size passed (max absolute probability difference about 2.97e-8).
- Batch-1 versus historical batch-16 comparison failed the strict probability criterion; maximum absolute difference 0.00449537, 208 images outside absolute tolerance 1e-4, zero binary or argmax mismatches. Individual batch-1 replay was exact in 24 separate requests and a fresh first request. The final deployment protocol was fixed to batch 1.
- Validation candidate threshold optimization was exploratory. Its apparent clean specificity improvement came with 21 additional false-negative events in perturbed evaluation. The candidate threshold was rejected, not silently tuned on the final test set.
- Final calibration and threshold lock passed 11,724 image-condition replay checks with zero decision mismatches. Worst perturbed sensitivity 99.0385%, worst perturbed FN 7, 9 unique tumor-labeled images ever missed across the 12 conditions.
- The 974 held-out files were verified against their manifest hashes before clean inference. Locked held-out results are presented in the model card. No fitting, threshold changes or model modification occurred during that evaluation.

### Source evidence paths to preserve locally

| Evidence | Local path or run |
|---|---|
| Reconstruction manifest | results/dataset_reconstruction/final_dataset_manifest.csv |
| Corrective comparison | results/corrective_cnn/cnn_comparison.csv |
| Corrective robustness | results/corrective_robustness_audit/run_20261226_065515_729262/ |
| Validation groups | results/corrective_audit/validation_groups.csv |
| Calibration | results/deployment_calibration/E1_Resolution/ |
| Single-image verification | results/deployment_verification/E1_Resolution/full/run_20261227_115200_382132/ |
| Calibrated robustness verification | results/calibrated_robustness/E1_Resolution/full/run_20261227_135724_800696/ |
| Frozen configuration | results/deployment_final/E1_Resolution/ |
| Held-out evaluation | results/held_out_final/E1_Resolution/run_20261228_055303_293785/ |
| Explanation audit | results/explainability_final/E1_Resolution/full/run_20261228_060148_100437/ |
| Backend smoke | results/backend_verification/run_20261228_060957_310219/ |

The original artifacts remain authoritative. Confirm exact contents on the development computer; this document is not a substitute for the run artifacts.

## Backend and web application QA

| Test | Status | Evidence and qualification |
|---|---|---|
| Encoded-file validation | Passed | 16 backend fixture checks, including unsupported formats and valid JPEG/PNG |
| Five validation images through real backend | Passed | 0 decision mismatches; max raw difference 7.35e-10; max calibrated difference 3.94e-10; max graph difference 0 |
| Synthetic HTTP API and records tests | Passed in build environment | 21 checks using a fixed test engine and temporary DB; not model inference |
| Real application launch and GPU inference | Passed | Author terminal and browser screenshots |
| All four dataset classification labels demonstrated | Passed | Manual examples, including one meningioma subtype error and other correct meningioma predictions; no formal test-set metric |
| Repeated same-image inference | Passed at displayed precision | Reported for no tumor, pituitary and glioma |
| Repeated initially misclassified meningioma | Unconfirmed | Do not infer exact repeatability from different images |
| Grad-CAM on/off | Passed at displayed precision | Author reported no prediction change when disabled |
| PNG alpha rejection | Passed live | Expected error: PNG alpha channels are unsupported |
| PDF/text/other unsupported non-image through live UI | Pending | Backend/HTTP synthetic tests already covered invalid content; manual live test unconfirmed |
| Reset and browser refresh | Passed live | Author report |
| Explicit save, automatic ID, persistence and delete | Passed live | Saved example screenshot and author confirmed persistence/deletion after refresh |
| Responsive layout at narrow viewport | Pending | CSS responsive layout implemented; live rendering at mobile width not confirmed |
| Drag-drop and clipboard image import | Implemented; pending explicit live test | Browser behavior may vary |
| Public security review, load testing, accessibility review | Not performed | Local research demo only |

The manual workflow is functional, not a clinical acceptance test. No end-user patient use is implied. The remaining QA checks can be done without reading the held-out partition, retraining, or changing the frozen decision policy.

## Evidence interpretation

The development team must preserve the negative findings (wrong subtype, missed tumors, false positives, acquisition confounding and batch differences). A probability displayed at 98–100% does not establish classification accuracy or a guarantee of correctness. The application displays model decisions faithfully; a model mistake is not automatically a front-end defect. An exact end-to-end comparison requires byte-identical input and the locked prediction reference, not only displayed rounded probabilities.
