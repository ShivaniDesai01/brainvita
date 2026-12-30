import os

os.environ.setdefault(
    "TF_FORCE_GPU_ALLOW_GROWTH", "true"
)

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import tensorflow as tf

from preprocessing import (
    CLASSES,
    IMAGE_SIZE,
    prepare_model_input
)


# ==========================================
# 1. CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parent

DATASET = ROOT / "reconstructed_dataset"

PIPELINE = "P1_Resize"

MODEL_FOLDER = (
    ROOT / "results" /
    "controlled_cnn" / PIPELINE
)

OUTPUT = (
    ROOT / "results" /
    "inference_reproducibility_P1_Resize"
)

OUTPUT.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 16
SEED = 42

NO_TUMOR_INDEX = CLASSES.index("notumor")

PROBABILITY_COLUMNS = [
    f"prob_{label}" for label in CLASSES
]

parser = argparse.ArgumentParser()

parser.add_argument(
    "--deterministic",
    action="store_true"
)

args = parser.parse_args()


# ==========================================
# 2. GPU CONFIGURATION
# ==========================================

gpus = tf.config.list_physical_devices("GPU")

for gpu in gpus:
    tf.config.experimental.set_memory_growth(
        gpu, True
    )

tf.keras.utils.set_random_seed(SEED)

if args.deterministic:
    tf.config.experimental.enable_op_determinism()

mode = (
    "deterministic"
    if args.deterministic
    else "default"
)

print("=" * 60)
print("BRAINVITA - INFERENCE REPRODUCIBILITY")
print("=" * 60)

print("GPU:", gpus)
print("TensorFlow:", tf.__version__)
print("Pipeline:", PIPELINE)
print("Execution mode:", mode)
print("Batch size:", BATCH_SIZE)


# ==========================================
# 3. LOAD VALIDATION MANIFEST
# ==========================================

manifest = pd.read_csv(
    MODEL_FOLDER / "validation_predictions.csv"
)

if len(manifest) != 977:
    raise RuntimeError(
        "Unexpected validation image count."
    )

if manifest["path"].duplicated().any():
    raise RuntimeError(
        "Duplicate validation paths."
    )

validation_root = (
    DATASET / "Validation"
).resolve()

for row in manifest.itertuples():

    relative = Path(row.path)

    if (
        relative.is_absolute()
        or len(relative.parts) != 3
        or relative.parts[0] != "Validation"
        or relative.parts[1] != row.true_class
        or ".." in relative.parts
    ):
        raise RuntimeError(
            f"Invalid validation path: {relative}"
        )

    resolved = (DATASET / relative).resolve()

    if (
        not resolved.is_relative_to(validation_root)
        or not resolved.is_file()
    ):
        raise RuntimeError(
            f"Invalid image: {resolved}"
        )

reference = manifest[
    PROBABILITY_COLUMNS
].to_numpy(dtype=np.float64)

reference_class = reference.argmax(axis=1)

reference_binary = (
    1 - reference[:, NO_TUMOR_INDEX] >= 0.5
)

print("Validation images:", len(manifest))


# ==========================================
# 4. PREPARE IDENTICAL INPUTS
# ==========================================

images = np.empty(
    (
        len(manifest),
        IMAGE_SIZE,
        IMAGE_SIZE,
        3
    ),
    dtype=np.float32
)

for i, relative_path in enumerate(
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

    images[i] = prepare_model_input(
        image, PIPELINE
    )

if not np.isfinite(images).all():
    raise RuntimeError("Non-finite model input.")

print("Input shape:", images.shape)
print("Input dtype:", images.dtype)

print(
    "Input memory (MiB):",
    round(images.nbytes / 1024**2, 2)
)


# ==========================================
# 5. LOAD EXISTING MODEL
# ==========================================

model = tf.keras.models.load_model(
    MODEL_FOLDER / "best_model.keras",
    compile=False
)

model.jit_compile = False

print("Model loaded successfully.")
print("Model dtype:", model.compute_dtype)


# ==========================================
# 6. DIRECT INFERENCE
# ==========================================

def direct_inference():

    outputs = []

    for start in range(
        0, len(images), BATCH_SIZE
    ):

        batch = images[
            start:start + BATCH_SIZE
        ]

        prediction = model(
            batch,
            training=False
        ).numpy()

        outputs.append(prediction)

    return np.concatenate(outputs, axis=0)


# ==========================================
# 7. MODEL.PREDICT INFERENCE
# ==========================================

def predict_inference():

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

    return model.predict(
        dataset,
        verbose=1
    )


# ==========================================
# 8. COMPARISON
# ==========================================

def compare(name, probabilities):

    if probabilities.shape != reference.shape:
        raise RuntimeError(
            "Prediction shape mismatch."
        )

    if not np.isfinite(probabilities).all():
        raise RuntimeError(
            "Non-finite probabilities."
        )

    if not np.allclose(
        probabilities.sum(axis=1),
        1.0,
        atol=1e-4
    ):
        raise RuntimeError(
            "Invalid probability sums."
        )

    difference = np.abs(
        probabilities - reference
    )

    predicted = probabilities.argmax(axis=1)

    binary = (
        1 - probabilities[:, NO_TUMOR_INDEX]
        >= 0.5
    )

    class_mismatch = (
        predicted != reference_class
    )

    binary_mismatch = (
        binary != reference_binary
    )

    result = {
        "method": name,
        "execution_mode": mode,
        "mean_difference": float(
            difference.mean()
        ),
        "median_difference": float(
            np.median(difference)
        ),
        "p95_difference": float(
            np.percentile(difference, 95)
        ),
        "p99_difference": float(
            np.percentile(difference, 99)
        ),
        "max_difference": float(
            difference.max()
        ),
        "values_above_0.001": int(
            (difference > 0.001).sum()
        ),
        "values_above_0.002": int(
            (difference > 0.002).sum()
        ),
        "multiclass_mismatches": int(
            class_mismatch.sum()
        ),
        "binary_mismatches": int(
            binary_mismatch.sum()
        )
    }

    print("\n" + "=" * 60)
    print("METHOD:", name)
    print("=" * 60)

    for key, value in result.items():
        print(f"{key}: {value}")

    print("\nAFFECTED IMAGE ANALYSIS")

    for filename in [
        "Training_Tr-me_310.jpg",
        "Testing_Te-gl_169.jpg"
    ]:

        matches = np.flatnonzero(
            manifest["path"].str.endswith(
                filename
            ).to_numpy()
        )

        if len(matches) != 1:
            raise RuntimeError(
                f"Unexpected matches: {filename}"
            )

        index = matches[0]

        print("\nImage:", filename)

        print(
            "Original class:",
            CLASSES[reference_class[index]]
        )

        print(
            "Current class:",
            CLASSES[predicted[index]]
        )

        for j, label in enumerate(CLASSES):

            print(
                f"{label:12s}"
                f" Reference: {reference[index,j]:.10f}"
                f" Current: {probabilities[index,j]:.10f}"
            )

        sorted_probs = np.sort(
            probabilities[index]
        )

        margin = (
            sorted_probs[-1] - sorted_probs[-2]
        )

        print(
            "Current top-2 margin:",
            float(margin)
        )

    details = manifest[
        ["path", "true_class"]
    ].copy()

    details["max_difference"] = (
        difference.max(axis=1)
    )

    details["multiclass_mismatch"] = (
        class_mismatch
    )

    details["binary_mismatch"] = (
        binary_mismatch
    )

    for j, label in enumerate(CLASSES):

        details[f"current_{label}"] = (
            probabilities[:, j]
        )

    details.to_csv(
        OUTPUT / f"{mode}_{name}_details.csv",
        index=False
    )

    return result


# ==========================================
# 9. EXECUTE EXPERIMENTS
# ==========================================

results = []

print("\nRunning direct inference...")

direct = direct_inference()

results.append(
    compare("direct", direct)
)

print("\nRunning model.predict inference...")

predicted = predict_inference()

results.append(
    compare("predict", predicted)
)

summary = pd.DataFrame(results)

summary.to_csv(
    OUTPUT / f"{mode}_summary.csv",
    index=False
)

print("\n" + "=" * 60)
print("EXPERIMENT SUMMARY")
print("=" * 60)

print(summary.to_string(index=False))

print("\nReports saved to:", OUTPUT)
print("Testing partition was not accessed.")
print("Existing models were not modified.")
print("No training was performed.")