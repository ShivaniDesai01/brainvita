import os

os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")

import gc
import json
import time
import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import tensorflow as tf

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

from preprocessing import (
    CLASSES,
    IMAGE_SIZE,
    prepare_model_input
)


# ==================================================
# 1. CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parent

DATASET = ROOT / "reconstructed_dataset"

MODEL_ROOT = ROOT / "results" / "corrective_cnn"

OUTPUT = ROOT / "results" / "corrective_robustness_audit"

PIPELINES = ["E0_Baseline","E1_Resolution","E2_Intensity","E3_Combined"]
import hashlib
if not __debug__:
    raise RuntimeError("Run without -O")
fingerprints = {}
groups = []
CONDITIONS = [
    "R0_Baseline",
    "R1_Mild_Blur",
    "R2_Moderate_Blur",
    "R3_Low_Brightness",
    "R4_High_Brightness",
    "R5_Low_Contrast",
    "R6_High_Contrast",
    "R7_Gaussian_Noise",
    "R8_Low_Resolution",
    "R9_JPEG_Compression",
    "R10_Border_Masking",
    "R11_Combined"
]

SEED = 42
BATCH_SIZE = 16

NO_TUMOR_INDEX = CLASSES.index("notumor")

PROBABILITY_COLUMNS = [
    f"prob_{label}" for label in CLASSES
]

parser = argparse.ArgumentParser()

parser.add_argument(
    "--pipeline",
    choices=PIPELINES,
    default=None
)

parser.add_argument(
    "--smoke-test",
    action="store_true"
)

args = parser.parse_args()

if args.smoke_test:
    OUTPUT = OUTPUT / "smoke_test"

OUTPUT.mkdir(parents=True, exist_ok=True)

tf.keras.utils.set_random_seed(SEED)

tf.config.experimental.enable_op_determinism()


for gpu in tf.config.list_physical_devices("GPU"):
    tf.config.experimental.set_memory_growth(
        gpu, True
    )


# ==================================================
# 2. PERTURBATION FUNCTIONS
# ==================================================

def adjust_brightness(image, factor):

    result = image.astype(np.float32) * factor

    return np.clip(
        result, 0, 255
    ).astype(np.uint8)


def adjust_contrast(image, factor):

    mask = image > 0

    if not mask.any():
        return image.copy()

    mean = image[mask].mean()

    result = (
        image.astype(np.float32) - mean
    ) * factor + mean

    result = np.clip(
        result, 0, 255
    ).astype(np.uint8)

    result[~mask] = 0

    return result


def add_noise(image, rng, sigma=5):

    noise = rng.normal(
        0, sigma, image.shape
    )

    result = (
        image.astype(np.float32) + noise
    )

    result = np.clip(
        result, 0, 255
    ).astype(np.uint8)

    result[image == 0] = 0

    return result


def reduce_resolution(image):

    h, w = image.shape

    reduced = cv2.resize(
        image,
        (max(1, w // 2), max(1, h // 2)),
        interpolation=cv2.INTER_AREA
    )

    return cv2.resize(
        reduced,
        (w, h),
        interpolation=cv2.INTER_LINEAR
    )


def jpeg_compression(image):

    success, encoded = cv2.imencode(
        ".jpg",
        image,
        [cv2.IMWRITE_JPEG_QUALITY, 40]
    )

    if not success:
        raise RuntimeError(
            "JPEG encoding failed"
        )

    decoded = cv2.imdecode(
        encoded,
        cv2.IMREAD_GRAYSCALE
    )

    if decoded is None:
        raise RuntimeError(
            "JPEG decoding failed"
        )

    return decoded


def mask_border(image):

    result = image.copy()

    h, w = image.shape

    bh = max(1, round(h * 0.05))
    bw = max(1, round(w * 0.05))

    result[:bh, :] = 0
    result[-bh:, :] = 0
    result[:, :bw] = 0
    result[:, -bw:] = 0

    return result


def perturb(image, condition, index):

    rng = np.random.default_rng(
        SEED + index
    )

    if condition == "R0_Baseline":
        return image.copy()

    if condition == "R1_Mild_Blur":
        return cv2.GaussianBlur(
            image, (3, 3), 0.6
        )

    if condition == "R2_Moderate_Blur":
        return cv2.GaussianBlur(
            image, (5, 5), 1.2
        )

    if condition == "R3_Low_Brightness":
        return adjust_brightness(
            image, 0.8
        )

    if condition == "R4_High_Brightness":
        return adjust_brightness(
            image, 1.2
        )

    if condition == "R5_Low_Contrast":
        return adjust_contrast(
            image, 0.8
        )

    if condition == "R6_High_Contrast":
        return adjust_contrast(
            image, 1.2
        )

    if condition == "R7_Gaussian_Noise":
        return add_noise(
            image, rng, sigma=5
        )

    if condition == "R8_Low_Resolution":
        return reduce_resolution(image)

    if condition == "R9_JPEG_Compression":
        return jpeg_compression(image)

    if condition == "R10_Border_Masking":
        return mask_border(image)

    if condition == "R11_Combined":

        result = cv2.GaussianBlur(
            image, (3, 3), 0.6
        )

        result = adjust_brightness(
            result, 0.9
        )

        result = add_noise(
            result, rng, sigma=3
        )

        return result

    raise ValueError(condition)


# ==================================================
# 3. LOAD VALIDATION MANIFEST
# ==================================================

def load_manifest(pipeline):

    path = (
        MODEL_ROOT / pipeline
        / "validation_predictions.csv"
    )

    df = pd.read_csv(path)

    assert len(df) == 977
    assert df["path"].is_unique

    assert df["true_class"].isin(
        CLASSES
    ).all()

    for relative_path, label in zip(
        df["path"], df["true_class"]
    ):

        parts = Path(relative_path).parts

        assert len(parts) >= 3
        assert parts[0] == "Validation"
        assert parts[1] == label
        assert ".." not in parts

        resolved = (
            DATASET / relative_path
        ).resolve()

        assert resolved.is_relative_to(
            (DATASET / "Validation").resolve()
        )

        assert resolved.is_file()

    historic = pd.read_csv(ROOT/"results/controlled_cnn/P2_Normalization/validation_predictions.csv")
    cols = ["path","true_class"]
    if not df[cols].equals(historic[cols]):
        raise ValueError("Historical P2 path order or labels differ; check before proceeding")
    meta = pd.read_csv(ROOT/"results/corrective_audit/combined_matched.csv").set_index("path")
    if not meta.index.is_unique or set(meta.index)!=set(df.path):
        raise ValueError("Metadata path mismatch")
    meta = meta.loc[df.path].reset_index()
    if not meta["class"].equals(df.true_class):
        raise ValueError("Metadata label mismatch")
    df["acquisition_group"] = meta.acquisition_group
    if df.acquisition_group.value_counts().to_dict() != dict(A_Neither=776,B_Low_resolution_only=92,C_Extreme_intensity_only=41,D_Both=68):
        raise ValueError("Group counts differ")
    df["original_index"] = np.arange(len(df))
    if args.smoke_test:

        sample = df.groupby('true_class',sort=False).head(5)
        batches = sample.original_index // BATCH_SIZE
        df = df.loc[(df.original_index // BATCH_SIZE).isin(batches)].reset_index(drop=True)
        print('Original batch smoke sample:', len(df), 'images')

    return df


# ==================================================
# 4. INFERENCE
# ==================================================


def predict_condition(
    model, manifest, pipeline, condition
):

    # STANDARDIZED INFERENCE E4

    images = np.empty(
        (
            len(manifest),
            IMAGE_SIZE,
            IMAGE_SIZE,
            3
        ),
        dtype=np.float32
    )

    for index, relative_path in enumerate(
        manifest["path"]
    ):

        image = cv2.imread(
            str(DATASET / relative_path),
            cv2.IMREAD_GRAYSCALE
        )

        if image is None:
            raise RuntimeError(
                f"Unreadable image: {relative_path}"
            )

        modified = perturb(
            image, condition, int(manifest.original_index.iat[index])
        )

        prepared = prepare_model_input(
            modified, "P2_Normalization"
        )

        if prepared.shape != (
            IMAGE_SIZE, IMAGE_SIZE, 3
        ):
            raise RuntimeError(
                f"Unexpected shape: {prepared.shape}"
            )

        if prepared.dtype != np.float32:
            raise RuntimeError(
                f"Unexpected dtype: {prepared.dtype}"
            )

        images[index] = prepared

    if not np.isfinite(images).all():
        raise RuntimeError(
            "Non-finite input values."
        )

    digest = hashlib.sha256(memoryview(images).cast("B")).hexdigest()
    if fingerprints.setdefault(condition,digest) != digest:
        raise RuntimeError("Model inputs differ: "+condition)
    print(condition, "input SHA256:", digest)
    dataset = tf.data.Dataset.from_tensor_slices(
        images
    )

    dataset = dataset.batch(
        BATCH_SIZE,
        drop_remainder=False
    )

    dataset = dataset.prefetch(
        tf.data.AUTOTUNE
    )

    model.jit_compile = False

    probabilities = model.predict(
        dataset,
        verbose=0
    )

    del dataset
    del images

    gc.collect()

    if probabilities.shape != (
        len(manifest), len(CLASSES)
    ):
        raise RuntimeError(
            "Prediction shape mismatch."
        )

    if not np.isfinite(probabilities).all():
        raise RuntimeError(
            "Non-finite predictions."
        )

    if not np.allclose(
        probabilities.sum(axis=1),
        1.0,
        atol=1e-4
    ):
        raise RuntimeError(
            "Invalid probability sums."
        )

    return probabilities


# ==================================================
# 5. EVALUATION
# ==================================================

def evaluate(y_true, probabilities):

    predicted = probabilities.argmax(axis=1)

    binary_true = (
        y_true != NO_TUMOR_INDEX
    ).astype(int)

    tumor_probability = (
        1 - probabilities[:, NO_TUMOR_INDEX]
    )

    binary_pred = (
        tumor_probability >= 0.5
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        binary_true,
        binary_pred,
        labels=[0, 1]
    ).ravel()

    metrics = {
        "multiclass_accuracy":
            accuracy_score(y_true, predicted),

        "multiclass_balanced_accuracy":
            balanced_accuracy_score(
                y_true, predicted
            ),

        "multiclass_macro_f1":
            f1_score(
                y_true, predicted,
                average="macro"
            ),

        "binary_accuracy":
            accuracy_score(
                binary_true, binary_pred
            ),

        "binary_balanced_accuracy":
            balanced_accuracy_score(
                binary_true, binary_pred
            ),

        "binary_macro_f1":
            f1_score(
                binary_true, binary_pred,
                average="macro"
            ),

        "binary_roc_auc":
            roc_auc_score(
                binary_true, tumor_probability
            ),

        "sensitivity": tp / (tp + fn),

        "specificity": tn / (tn + fp),

        "false_negatives": int(fn),

        "false_positives": int(fp)
    }

    for index, label in enumerate(CLASSES):

        mask = y_true == index

        metrics[f"recall_{label}"] = float(
            np.mean(predicted[mask] == index)
        )

    return metrics


# ==================================================
# 6. RUN ROBUSTNESS EXPERIMENTS
# ==================================================

def run_pipeline(pipeline):

    print("\n" + "=" * 60)
    print(pipeline)
    print("=" * 60)

    folder = OUTPUT / pipeline
    folder.mkdir(exist_ok=True)

    manifest = load_manifest(pipeline)

    y_true = manifest["true_class"].map(
        {label: i for i, label in enumerate(CLASSES)}
    ).to_numpy()

    model = tf.keras.models.load_model(
        MODEL_ROOT / pipeline / "best_model.keras",
        compile=False
    )

    results = []

    baseline = None
    baseline_probabilities = None

    conditions = (
        ["R0_Baseline", "R1_Mild_Blur", "R7_Gaussian_Noise", "R11_Combined"]
        if args.smoke_test
        else CONDITIONS
    )

    for condition in conditions:

        start = time.perf_counter()

        probabilities = predict_condition(
            model,
            manifest,
            pipeline,
            condition
        )

        metrics = evaluate(
            y_true, probabilities
        )

        if condition == "R0_Baseline":

            reference = manifest[
                PROBABILITY_COLUMNS
            ].to_numpy()

            difference = np.abs(
                probabilities - reference
            )

            print(
                "Baseline mean probability difference:",
                difference.mean()
            )

            print(
                "Baseline maximum probability difference:",
                difference.max()
            )

            reference_predictions = (
                reference.argmax(axis=1)
            )

            reference_binary = (
                1 - reference[:, NO_TUMOR_INDEX]
                >= 0.5
            )

            actual_binary = (
                1 - probabilities[:, NO_TUMOR_INDEX]
                >= 0.5
            )

            # ==========================================
            # DETAILED BASELINE DIAGNOSTICS
            # ==========================================

            probability_ok = np.allclose(
                probabilities,
                reference,
                atol=1e-6,
                rtol=0.0
            )

            actual_predictions = probabilities.argmax(axis=1)

            multiclass_mismatch = (
                actual_predictions != reference_predictions
            )

            binary_mismatch = (
                actual_binary != reference_binary
            )

            probability_mismatch = ~np.isclose(
                probabilities,
                reference,
                atol=1e-6,
                rtol=0.0
            )

            affected_images = probability_mismatch.any(axis=1)

            print("\n" + "=" * 60)
            print("DETAILED BASELINE DIAGNOSTICS")
            print("=" * 60)

            print("Pipeline:", pipeline)
            print("Total images:", len(manifest))
            print("Probability verification:", probability_ok)

            print(
                "Probability values outside tolerance:",
                int(probability_mismatch.sum())
            )

            print(
                "Images outside tolerance:",
                int(affected_images.sum())
            )

            print(
                "Multiclass prediction mismatches:",
                int(multiclass_mismatch.sum())
            )

            print(
                "Binary prediction mismatches:",
                int(binary_mismatch.sum())
            )

            print("Mean absolute difference:", difference.mean())
            print("Median absolute difference:", np.median(difference))
            print("95th percentile:", np.percentile(difference, 95))
            print("99th percentile:", np.percentile(difference, 99))
            print("Maximum absolute difference:", difference.max())

            print("Model compute dtype:", model.compute_dtype)

            print(
                "Global precision policy:",
                tf.keras.mixed_precision.global_policy()
            )

            print("\nBASELINE METRICS")

            for key, value in metrics.items():
                print(f"{key}: {value}")

            diagnostic_df = manifest[
                ["path", "true_class"]
            ].copy()

            diagnostic_df["max_probability_difference"] = (
                difference.max(axis=1)
            )

            diagnostic_df["reference_class"] = [
                CLASSES[i] for i in reference_predictions
            ]

            diagnostic_df["current_class"] = [
                CLASSES[i] for i in actual_predictions
            ]

            diagnostic_df["reference_tumor_probability"] = (
                1 - reference[:, NO_TUMOR_INDEX]
            )

            diagnostic_df["current_tumor_probability"] = (
                1 - probabilities[:, NO_TUMOR_INDEX]
            )

            diagnostic_df["multiclass_mismatch"] = (
                multiclass_mismatch
            )

            diagnostic_df["binary_mismatch"] = binary_mismatch

            diagnostic_df["outside_tolerance"] = affected_images

            diagnostic_df.to_csv(
                folder / "baseline_diagnostics.csv",
                index=False
            )

            print("\nTOP 10 PROBABILITY DIFFERENCES")

            print(
                diagnostic_df.nlargest(
                    10,
                    "max_probability_difference"
                ).to_string(index=False)
            )

            print("\nCHANGED CLASSIFICATIONS")

            changed = diagnostic_df[
                multiclass_mismatch | binary_mismatch
            ]

            if changed.empty:
                print("No classification changes.")
            else:
                print(changed.head(20).to_string(index=False))

            print("=" * 60)

            if (
                not probability_ok
                or multiclass_mismatch.any()
                or binary_mismatch.any()
            ):
                raise RuntimeError(
                    "Baseline verification failed. Diagnostics saved."
                )

            baseline = metrics.copy()

            baseline_probabilities = (
                probabilities.copy()
            )

            print("Baseline verification: PASSED")

        metrics["pipeline"] = pipeline
        metrics["condition"] = condition

        metrics["multiclass_drop_pp"] = 100 * (
            baseline["multiclass_balanced_accuracy"]
            - metrics["multiclass_balanced_accuracy"]
        )

        metrics["binary_drop_pp"] = 100 * (
            baseline["binary_balanced_accuracy"]
            - metrics["binary_balanced_accuracy"]
        )

        metrics["additional_false_negatives"] = (
            metrics["false_negatives"]
            - baseline["false_negatives"]
        )

        metrics["prediction_flip_rate"] = float(
            np.mean(
                probabilities.argmax(axis=1)
                != baseline_probabilities.argmax(axis=1)
            )
        )

        binary_true = y_true != NO_TUMOR_INDEX

        baseline_detected = (
            1 - baseline_probabilities[:, NO_TUMOR_INDEX]
            >= 0.5
        )

        current_detected = (
            1 - probabilities[:, NO_TUMOR_INDEX]
            >= 0.5
        )

        metrics["new_false_negatives"] = int(
            np.sum(
                binary_true
                & baseline_detected
                & ~current_detected
            )
        )

        metrics["recovered_false_negatives"] = int(
            np.sum(
                binary_true
                & ~baseline_detected
                & current_detected
            )
        )

        metrics["seconds"] = (
            time.perf_counter() - start
        )

        results.append(metrics)

        predictions = manifest[
            ["path", "true_class"]
        ].copy()

        predictions["predicted_class"] = [
            CLASSES[i]
            for i in probabilities.argmax(axis=1)
        ]

        predictions["tumor_probability"] = (
            1 - probabilities[:, NO_TUMOR_INDEX]
        )

        predictions["binary_true"] = (
            binary_true.astype(int)
        )

        predictions["binary_prediction"] = (
            current_detected.astype(int)
        )

        for index, column in enumerate(
            PROBABILITY_COLUMNS
        ):

            predictions[column] = (
                probabilities[:, index]
            )

        predictions["acquisition_group"] = manifest.acquisition_group
        for group, part in predictions.groupby("acquisition_group"):
            idx = part.index.to_numpy()
            pos = binary_true[idx]
            det = current_detected[idx]
            fn = int((pos & ~det).sum())
            fp = int((~pos & det).sum())
            groups.append(dict(pipeline=pipeline, condition=condition, group=group,
                images=len(idx), tumors=int(pos.sum()), notumor=int((~pos).sum()),
                FN=fn, FP=fp, sensitivity=det[pos].mean() if pos.any() else np.nan,
                specificity=(~det[~pos]).mean() if (~pos).any() else np.nan,
                multiclass_accuracy=(part.true_class==part.predicted_class).mean(),
                new_false_negatives=int((pos & baseline_detected[idx] & ~det).sum()),
                recovered_false_negatives=int((pos & ~baseline_detected[idx] & det).sum())))
        predictions.to_csv(
            folder / f"{condition}_predictions.csv",
            index=False
        )

        print(
            f"{condition:25s} "
            f"Multi BA: "
            f"{metrics['multiclass_balanced_accuracy']:.2%} "
            f"Binary BA: "
            f"{metrics['binary_balanced_accuracy']:.2%} "
            f"FN: {metrics['false_negatives']:3d} "
            f"Time: {metrics['seconds']:.1f}s"
        )

    df = pd.DataFrame(results)

    df.to_csv(
        folder / "robustness_metrics.csv",
        index=False
    )

    del model

    tf.keras.backend.clear_session()
    gc.collect()


# ==================================================
# 7. COMPARISON REPORTS
# ==================================================

def generate_comparison():

    frames = []

    for pipeline in PIPELINES:

        path = (
            OUTPUT / pipeline
            / "robustness_metrics.csv"
        )

        if path.exists():
            frames.append(pd.read_csv(path))

    if not frames:
        return

    df = pd.concat(
        frames, ignore_index=True
    )

    df.to_csv(
        OUTPUT / "robustness_comparison.csv",
        index=False
    )

    modified = df[
        df["condition"] != "R0_Baseline"
    ]

    summary = modified.groupby(
        "pipeline"
    ).agg(
        mean_multiclass_ba=(
            "multiclass_balanced_accuracy", "mean"
        ),

        worst_multiclass_ba=(
            "multiclass_balanced_accuracy", "min"
        ),

        mean_binary_ba=(
            "binary_balanced_accuracy", "mean"
        ),

        worst_binary_ba=(
            "binary_balanced_accuracy", "min"
        ),

        mean_sensitivity=(
            "sensitivity", "mean"
        ),

        worst_sensitivity=(
            "sensitivity", "min"
        ),

        mean_multiclass_drop_pp=(
            "multiclass_drop_pp", "mean"
        ),

        mean_binary_drop_pp=(
            "binary_drop_pp", "mean"
        ),

        worst_false_negatives=(
            "false_negatives", "max"
        ),

        mean_prediction_flip_rate=(
            "prediction_flip_rate", "mean"
        ),

        worst_new_false_negatives=(
            "new_false_negatives", "max"
        )
    ).reset_index()

    summary.to_csv(
        OUTPUT / "robustness_summary.csv",
        index=False
    )

    print("\nROBUSTNESS SUMMARY")

    print(
        summary.round(4).to_string(index=False)
    )

    graph_metrics = {
        "multiclass_balanced_accuracy":
            "Multiclass Balanced Accuracy",

        "binary_balanced_accuracy":
            "Binary Balanced Accuracy",

        "sensitivity":
            "Tumor Sensitivity",

        "false_negatives":
            "False Negatives",

        "prediction_flip_rate":
            "Prediction Flip Rate"
    }

    for metric, title in graph_metrics.items():

        table = df.pivot(
            index="condition",
            columns="pipeline",
            values=metric
        )

        table = table.reindex([
            c for c in CONDITIONS
            if c in table.index
        ])

        if metric != "false_negatives":
            table = table * 100

        ax = table.plot(
            kind="bar",
            figsize=(16, 7)
        )

        ax.set_title(
            f"BRAINVITA - {title}"
        )

        ax.set_ylabel(
            "Count"
            if metric == "false_negatives"
            else "Percentage (%)"
        )

        plt.xticks(rotation=35, ha="right")
        plt.tight_layout()

        plt.savefig(
            OUTPUT / f"{metric}.png",
            dpi=180
        )

        plt.close()


# ==================================================
# 8. MAIN
# ==================================================

if __name__ == "__main__":

    print("=" * 60)
    print("BRAINVITA - CNN Robustness Audit")
    print("=" * 60)

    print("GPU:", tf.config.list_physical_devices("GPU"))
    print("Smoke test:", args.smoke_test)

    selected = (
        [args.pipeline]
        if args.pipeline
        else PIPELINES
    )

    from datetime import datetime
    OUTPUT = OUTPUT / datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
    OUTPUT.mkdir(exist_ok=False)
    print("Run directory:",OUTPUT)
    configuration = {
        "models": selected, "preprocessing":"P2_Normalization",
        "seed": SEED,
        "batch_size": BATCH_SIZE,
        "threshold": 0.5,
        "baseline_absolute_tolerance": 1e-6,
        "baseline_relative_tolerance": 0.0,
        "allowed_multiclass_mismatches": 0,
        "allowed_binary_mismatches": 0,
        "partition": "Validation",
        "perturbation_stage": "Before preprocessing",
        "conditions": [CONDITIONS[i] for i in (0,1,7,11)] if args.smoke_test else CONDITIONS,
        "smoke_test": args.smoke_test
    }

    with open(
        OUTPUT / "configuration.json", "w"
    ) as file:

        json.dump(
            configuration, file, indent=4
        )

    for pipeline in selected:
        run_pipeline(pipeline)

    pd.DataFrame(groups).to_csv(OUTPUT/"subgroup_metrics.csv",index=False)
    (OUTPUT/"input_hashes.json").write_text(json.dumps(fingerprints,indent=2))
    generate_comparison()

    print("\n" + "=" * 60)
    print("CNN ROBUSTNESS AUDIT COMPLETED")
    print("=" * 60)

    print("Reports saved to:", OUTPUT)

    print("Testing partition was not accessed.")
    print("No dataset images were modified.")
    print("No existing models were modified.")
    print("No models were trained.")
