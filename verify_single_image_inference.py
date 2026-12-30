"""BrainVita: validation-only single-image inference consistency audit.

Place this file in ~/brainvita, next to preprocessing.py.
Run: python -u verify_single_image_inference.py --smoke-test
     python -u verify_single_image_inference.py

Uses the selected E1 model as-is; no fitting, testing partition access,
threshold selection or changes to existing files.
"""
import argparse
import gc
import hashlib
import json
import os
import time
from datetime import datetime
from pathlib import Path

os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "results/corrective_cnn/E1_Resolution/best_model.keras"
REFERENCE = MODEL.parent / "validation_predictions.csv"
VALIDATION = ROOT / "reconstructed_dataset/Validation"
OUTPUT = ROOT / "results/deployment_verification/E1_Resolution"
CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]
EXPECTED_COUNTS = {"glioma": 253, "meningioma": 213, "notumor": 249, "pituitary": 262}
PROB_COLS = ["prob_" + name for name in CLASSES]
NO_TUMOR_INDEX = CLASSES.index("notumor")
BATCH_SIZE = 16
IMAGE_SIZE = 224
SEED = 42
THRESHOLD = 0.5
REPLAY_ATOL = 1e-6
# Engineering criterion chosen BEFORE seeing singleton results:
# 0.0001 probability units = 0.01 percentage points.
# This is not a clinical safety criterion.
SINGLE_ATOL = 1e-4
EXPECTED_FULL_INPUT_SHA256 = (
    "df6193ec780b861d7596611165b5d3ca3e161da2c8f71e9b48947f6b0720efe4"
)


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def verify_probabilities(p, n):
    check(p.shape == (n, len(CLASSES)), f"Unexpected probability shape: {p.shape}")
    check(np.isfinite(p).all(), "Non-finite probabilities")
    check(((p >= 0) & (p <= 1)).all(), "Probabilities outside [0, 1]")
    check(np.allclose(p.sum(axis=1), 1, rtol=0, atol=1e-4), "Invalid probability sums")


def binary(p):
    return (1.0 - p[:, NO_TUMOR_INDEX]) >= THRESHOLD


def stats(actual, reference, y, atol):
    diff = np.abs(actual.astype(np.float64) - reference.astype(np.float64))
    multi_diff = actual.argmax(axis=1) != reference.argmax(axis=1)
    binary_diff = binary(actual) != binary(reference)
    t = y != NO_TUMOR_INDEX
    new_fn = t & binary(reference) & ~binary(actual)
    recovered_fn = t & ~binary(reference) & binary(actual)
    return {
        "images": int(len(y)),
        "mean_abs_probability_difference": float(diff.mean()),
        "p99_abs_probability_difference": float(np.quantile(diff, .99)),
        "max_abs_probability_difference": float(diff.max()),
        "images_outside_atol": int((diff.max(axis=1) > atol).sum()),
        "multiclass_mismatches": int(multi_diff.sum()),
        "binary_mismatches": int(binary_diff.sum()),
        "new_false_negatives": int(new_fn.sum()),
        "recovered_false_negatives": int(recovered_fn.sum()),
        "strict_1e_6_probability_match": bool((diff <= REPLAY_ATOL).all()),
        "absolute_tolerance": atol,
        "pass": bool((diff <= atol).all() and not multi_diff.any() and not binary_diff.any()),
    }


def metrics(p, y):
    t = y != NO_TUMOR_INDEX
    b = binary(p)
    return {
        "multiclass_accuracy": float((p.argmax(axis=1) == y).mean()),
        "multiclass_balanced_accuracy": float(balanced_accuracy_score(y, p.argmax(axis=1))),
        "binary_balanced_accuracy": float(balanced_accuracy_score(t, b)),
        "sensitivity": float(b[t].mean()),
        "specificity": float((~b[~t]).mean()),
        "false_negatives": int((t & ~b).sum()),
        "false_positives": int((~t & b).sum()),
    }


def load_manifest(smoke):
    df = pd.read_csv(REFERENCE)
    required = {"path", "true_class", *PROB_COLS}
    check(required.issubset(df.columns), "Missing manifest columns")
    check(len(df) == df.path.nunique() == 977, "Expected 977 unique validation paths")
    check(df.true_class.value_counts().to_dict() == EXPECTED_COUNTS, "Validation counts differ")
    check(not df[list(required)].isna().any().any(), "Missing manifest values")
    hist = pd.read_csv(ROOT / "results/controlled_cnn/P2_Normalization/validation_predictions.csv")
    check(df[["path", "true_class"]].equals(hist[["path", "true_class"]]),
          "Historical validation order or labels differ")
    df["original_index"] = np.arange(len(df))
    # Keep complete ORIGINAL batches, including the final partial batch.
    # An arbitrary subset would change the replay's batch composition.
    if smoke:
        first = df.groupby("true_class", sort=False).head(5).original_index // BATCH_SIZE
        batches = set(first) | {int(df.original_index.iloc[-1] // BATCH_SIZE)}
        df = df[df.original_index.floordiv(BATCH_SIZE).isin(batches)].reset_index(drop=True)
    paths = []
    val_root = VALIDATION.resolve()
    check(val_root == VALIDATION.absolute(), "Validation root is redirected")
    for rel, label in zip(df.path, df.true_class):
        path = Path(rel)
        check(not path.is_absolute() and len(path.parts) == 3 and
              path.parts[:2] == ("Validation", label) and ".." not in path.parts,
              f"Unsafe or invalid validation path: {rel}")
        target = (VALIDATION.parent / path).resolve()
        check(target.is_relative_to(val_root) and target.is_file(),
              f"Missing image or path outside validation: {rel}")
        paths.append(target)
    return df, paths


def prepare_inputs(paths, cv2, prepare_model_input):
    images = np.empty((len(paths), IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.float32)
    for i, path in enumerate(paths):
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        check(img is not None, f"Unreadable validation image: {path}")
        x = prepare_model_input(img, "P2_Normalization")
        check(x.shape == (IMAGE_SIZE, IMAGE_SIZE, 3) and x.dtype == np.float32,
              f"Invalid preprocessed input: {path}")
        check(np.isfinite(x).all() and x.min() >= 0 and x.max() <= 255,
              f"Invalid preprocessed pixel values: {path}")
        images[i] = x
    return images


def predict(model, images, batch_size, tf):
    ds = tf.data.Dataset.from_tensor_slices(images)
    ds = ds.batch(batch_size, drop_remainder=False).prefetch(tf.data.AUTOTUNE)
    p = np.asarray(model.predict(ds, verbose=0))
    verify_probabilities(p, len(images))
    return p


def load_model(tf):
    model = tf.keras.models.load_model(MODEL, compile=False)
    model.jit_compile = False
    model.run_eagerly = False
    check(tuple(model.input_shape[1:]) == (224, 224, 3), "Unexpected model input shape")
    check(model.output_shape[-1] == len(CLASSES), "Unexpected model output shape")
    check(str(model.compute_dtype) == "float32", "Model compute dtype must be float32")
    return model


def request_indices(ref, y):
    # Cover all classes, near-multiclass ties, near-binary thresholds,
    # and all baseline false negatives.
    ordered = np.sort(ref, axis=1)
    margin = ordered[:, -1] - ordered[:, -2]
    bmargin = np.abs(1.0 - ref[:, NO_TUMOR_INDEX] - THRESHOLD)
    idx = set(np.argsort(margin, kind="stable")[:6])
    idx.update(np.argsort(bmargin, kind="stable")[:6])
    idx.update(np.flatnonzero((y != NO_TUMOR_INDEX) & ~binary(ref)))
    for c in range(len(CLASSES)):
        idx.update(np.flatnonzero(y == c)[:2])
    return np.array(sorted(idx), dtype=int)


def row_report(df, ref, replay, single):
    out = df[["path", "true_class", "original_index"]].copy()
    for prefix, p in [("reference", ref), ("batch16", replay), ("batch1", single)]:
        for i, c in enumerate(CLASSES):
            out[f"{prefix}_prob_{c}"] = p[:, i]
        out[f"{prefix}_predicted_class"] = np.array(CLASSES)[p.argmax(axis=1)]
        out[f"{prefix}_tumor_probability"] = 1-p[:, NO_TUMOR_INDEX]
        out[f"{prefix}_binary_prediction"] = binary(p).astype(int)
    out["batch16_max_abs_difference_from_reference"] = np.max(np.abs(replay-ref), axis=1)
    out["batch1_max_abs_difference_from_batch16"] = np.max(np.abs(single-replay), axis=1)
    out["batch1_max_abs_difference_from_reference"] = np.max(np.abs(single-ref), axis=1)
    out["multiclass_changed"] = replay.argmax(axis=1) != single.argmax(axis=1)
    out["binary_changed"] = binary(replay) != binary(single)
    out["outside_single_atol"] = out["batch1_max_abs_difference_from_batch16"] > SINGLE_ATOL
    sorted_ref = np.sort(ref, axis=1)
    out["reference_multiclass_margin"] = sorted_ref[:, -1]-sorted_ref[:, -2]
    out["reference_binary_margin"] = np.abs(1-ref[:, NO_TUMOR_INDEX]-THRESHOLD)
    return out


def report(name, data):
    print("\n" + name, flush=True)
    for key in ("images", "mean_abs_probability_difference", "p99_abs_probability_difference",
                "max_abs_probability_difference", "images_outside_atol",
                "multiclass_mismatches", "binary_mismatches", "new_false_negatives",
                "strict_1e_6_probability_match", "absolute_tolerance", "pass"):
        print(f"  {key}: {data[key]}")


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    import cv2
    import tensorflow as tf
    import preprocessing

    check(list(preprocessing.CLASSES) == CLASSES and preprocessing.IMAGE_SIZE == IMAGE_SIZE,
          "Preprocessing class ordering or size changed")
    gpus = tf.config.list_physical_devices("GPU")
    check(bool(gpus), "GPU not detected; use the original training environment")
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    tf.keras.utils.set_random_seed(SEED)
    tf.config.experimental.enable_op_determinism()
    check(str(tf.keras.mixed_precision.global_policy().name) == "float32",
          "Expected float32 global policy")

    out = OUTPUT / ("smoke_test" if args.smoke_test else "full")
    out = out / datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True, exist_ok=False)
    print("=" * 60)
    print("BRAINVITA - SINGLE IMAGE INFERENCE VERIFICATION")
    print("=" * 60)
    print("Model: E1_Resolution")
    print("Smoke test:", args.smoke_test)
    print("Reports:", out)

    df, paths = load_manifest(args.smoke_test)
    y = df.true_class.map({c:i for i,c in enumerate(CLASSES)}).to_numpy()
    ref = df[PROB_COLS].to_numpy(dtype=np.float64)
    verify_probabilities(ref, len(df))
    print("Validation images:", len(df))
    images = prepare_inputs(paths, cv2, preprocessing.prepare_model_input)
    digest = hashlib.sha256(memoryview(images).cast("B")).hexdigest()
    print("Input SHA256:", digest)
    file_ids = {
        "model_sha256": sha256(MODEL),
        "reference_csv_sha256": sha256(REFERENCE),
        "preprocessing_sha256": sha256(Path(preprocessing.__file__)),
    }
    cfg = {
        **file_ids, "model": str(MODEL.relative_to(ROOT)), "pipeline": "P2_Normalization",
        "images": len(df), "smoke_test": args.smoke_test, "input_sha256": digest,
        "historical_full_input_sha256": EXPECTED_FULL_INPUT_SHA256,
        "full_input_hash_match": None if args.smoke_test else digest == EXPECTED_FULL_INPUT_SHA256,
        "class_order": CLASSES, "batch_size_reference": BATCH_SIZE, "batch_size_single": 1,
        "threshold_for_comparison_only": THRESHOLD, "seed": SEED, "replay_atol": REPLAY_ATOL,
        "single_atol": SINGLE_ATOL, "tensorflow": tf.__version__, "opencv": cv2.__version__,
        "numpy": np.__version__,
        "gpu": [str(tf.config.experimental.get_device_details(g)) for g in gpus],
        "inference": "model.predict(tf.data.Dataset.batch(...).prefetch(AUTOTUNE))",
        "jit_compile": False, "op_determinism": True, "compute_dtype": "float32",
        "scope": "Validation only; no calibration, training or final test",
    }
    write_json(out/"configuration.json", cfg)
    check(args.smoke_test or cfg["full_input_hash_match"],
          "Full preprocessed input hash differs from historical audit. Stop and investigate.")

    print("\n1. Replaying original batch-16 inference...", flush=True)
    model = load_model(tf)
    start = time.perf_counter()
    replay = predict(model, images, BATCH_SIZE, tf)
    replay_seconds = time.perf_counter() - start
    replay_result = stats(replay, ref, y, REPLAY_ATOL)
    report("REFERENCE REPLAY", replay_result)
    write_json(out/"reference_replay.json", replay_result)
    if not replay_result["pass"]:
        bad = df[["path", "true_class", "original_index"]].copy()
        bad["max_abs_probability_difference"] = np.max(np.abs(replay-ref), axis=1)
        bad["reference_class"] = np.array(CLASSES)[ref.argmax(axis=1)]
        bad["replay_class"] = np.array(CLASSES)[replay.argmax(axis=1)]
        bad["reference_binary"] = binary(ref).astype(int)
        bad["replay_binary"] = binary(replay).astype(int)
        bad.to_csv(out/"reference_diagnostics.csv", index=False)
        check(False, "Reference replay FAILED. Do not interpret singleton results.")

    del model
    tf.keras.backend.clear_session()
    gc.collect()
    tf.keras.utils.set_random_seed(SEED)
    # Fresh model: no previously traced batch-16 graph.
    model = load_model(tf)

    print("\n2. Predicting each validation image as a batch of one...", flush=True)
    # Begin with a fresh single request to mirror application startup.
    ids = request_indices(ref, y)
    cold_index = int(ids[0])
    cold = predict(model, images[cold_index:cold_index+1], 1, tf)
    start = time.perf_counter()
    single = predict(model, images, 1, tf)
    single_seconds = time.perf_counter() - start
    single_result = stats(single, replay, y, SINGLE_ATOL)
    historical_single_result = stats(single, ref, y, SINGLE_ATOL)
    report("BATCH 1 VS BATCH 16", single_result)
    report("BATCH 1 VS HISTORICAL REFERENCE", historical_single_result)

    print(f"\n3. Verifying {len(ids)} separate one-image requests...", flush=True)
    requests = np.concatenate([predict(model, images[i:i+1], 1, tf) for i in ids], axis=0)
    request_result = stats(requests, single[ids], y[ids], REPLAY_ATOL)
    cold_result = stats(cold, single[cold_index:cold_index+1], y[cold_index:cold_index+1], REPLAY_ATOL)
    report("INDIVIDUAL REQUESTS VS BATCH-1 SWEEP", request_result)
    report("FRESH FIRST REQUEST VS BATCH-1 SWEEP", cold_result)

    rr = row_report(df, ref, replay, single)
    rr.to_csv(out/"per_image_predictions.csv", index=False)
    changed = rr.multiclass_changed | rr.binary_changed | rr.outside_single_atol
    rr.loc[changed].to_csv(out/"discrepancies.csv", index=False)
    probe = rr.iloc[ids][["path", "true_class", "original_index"]].copy()
    for i,c in enumerate(CLASSES):
        probe[f"request_prob_{c}"] = requests[:, i]
        probe[f"sweep_prob_{c}"] = single[ids, i]
    probe["max_abs_probability_difference"] = np.max(np.abs(requests-single[ids]), axis=1)
    probe["multiclass_changed"] = requests.argmax(axis=1) != single[ids].argmax(axis=1)
    probe["binary_changed"] = binary(requests) != binary(single[ids])
    probe.to_csv(out/"individual_requests.csv", index=False)

    # Verify both model and reference artifacts stayed unchanged.
    check(sha256(MODEL) == file_ids["model_sha256"], "Model file changed during verification")
    check(sha256(REFERENCE) == file_ids["reference_csv_sha256"], "Reference file changed")
    check(sha256(Path(preprocessing.__file__)) == file_ids["preprocessing_sha256"],
          "Preprocessing file changed")
    passed = all(x["pass"] for x in [replay_result, single_result, historical_single_result,
                                    request_result, cold_result])
    results = {
        "scope": "smoke_test" if args.smoke_test else "full_validation",
        "status": "PASS" if passed else "INVESTIGATE",
        "reference_replay": replay_result, "batch1_vs_batch16": single_result,
        "batch1_vs_historical": historical_single_result,
        "individual_requests": request_result, "cold_request": cold_result,
        "metrics_reference": metrics(ref, y), "metrics_batch16": metrics(replay, y),
        "metrics_batch1": metrics(single, y), "batch16_seconds": replay_seconds,
        "batch1_seconds": single_seconds,
        "notes": "Acceptance is an engineering consistency check on this validation split and environment, not a clinical validation."
    }
    write_json(out/"summary.json", results)
    print("\n" + "=" * 60)
    print("SINGLE IMAGE INFERENCE:", results["status"])
    print("Reference false negatives:", results["metrics_reference"]["false_negatives"])
    print("Batch-1 false negatives:", results["metrics_batch1"]["false_negatives"])
    print("Reference false positives:", results["metrics_reference"]["false_positives"])
    print("Batch-1 false positives:", results["metrics_batch1"]["false_positives"])
    print("Reports saved to:", out)
    print("Testing partition not accessed. No training or model changes.")
    print("=" * 60)
    if not passed:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
