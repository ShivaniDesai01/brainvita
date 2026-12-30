
import os

os.environ["TF_FORCE_GPU_ALLOW_GROWTH"] = "true"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import tensorflow as tf

for gpu in tf.config.list_physical_devices("GPU"):
    tf.config.experimental.set_memory_growth(gpu, True)

import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("WebAgg")

matplotlib.rcParams["webagg.address"] = "127.0.0.1"
matplotlib.rcParams["webagg.port"] = 8988
matplotlib.rcParams["webagg.open_in_browser"] = False

import matplotlib.pyplot as plt

from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    f1_score,
    roc_curve,
    roc_auc_score,
    precision_recall_curve,
    average_precision_score
)

# ==========================================
# 1. CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parent

MODEL_DIR = ROOT / "model"
RESULTS_DIR = ROOT / "results" / "threshold"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

IMG_SIZE = 224
BATCH_SIZE = 16

TARGET_SENSITIVITY = 0.99
MIN_SPECIFICITY = 0.90

print("\nBRAINVITA - Threshold Optimization")
print("=" * 65)

# ==========================================
# 2. LOAD CLASS NAMES
# ==========================================

with open(MODEL_DIR / "class_names.json") as file:
    CLASSES = json.load(file)

NO_TUMOR = CLASSES.index("notumor")

TUMOR_CLASSES = [
    i for i in range(len(CLASSES))
    if i != NO_TUMOR
]

# ==========================================
# 3. RESTORE VALIDATION DATASET
# ==========================================

split_df = pd.read_csv(
    MODEL_DIR / "dataset_split.csv"
)

val_df = split_df[
    split_df["split"] == "Validation"
]

paths = val_df["image_path"].astype(str).to_numpy()

labels = val_df["label"].to_numpy(dtype=np.int32)

binary_labels = (labels != NO_TUMOR).astype(int)

print("Validation images:", len(paths))
print("Tumor images:", binary_labels.sum())
print("No-tumor images:", (binary_labels == 0).sum())

# ==========================================
# 4. IMAGE PREPROCESSING
# ==========================================

def preprocess_image(path, label):

    image = tf.io.read_file(path)

    image = tf.io.decode_image(
        image,
        channels=3,
        expand_animations=False
    )

    image.set_shape([None, None, 3])

    image = tf.image.resize_with_pad(
        image,
        IMG_SIZE,
        IMG_SIZE
    )

    image = tf.cast(image, tf.float32)

    return image, label


dataset = tf.data.Dataset.from_tensor_slices(
    (paths, labels)
)

dataset = dataset.map(
    preprocess_image,
    num_parallel_calls=tf.data.AUTOTUNE
)

dataset = dataset.batch(BATCH_SIZE)

dataset = dataset.prefetch(tf.data.AUTOTUNE)

# ==========================================
# 5. THRESHOLD-BASED CLASSIFICATION
# ==========================================

def classify(probabilities, threshold):

    tumor_scores = 1 - probabilities[:, NO_TUMOR]

    best_tumor = np.array(TUMOR_CLASSES)[
        np.argmax(
            probabilities[:, TUMOR_CLASSES],
            axis=1
        )
    ]

    predictions = np.where(
        tumor_scores >= threshold,
        best_tumor,
        NO_TUMOR
    )

    return predictions


# ==========================================
# 6. CALCULATE METRICS
# ==========================================

def calculate_metrics(predictions):

    binary_predictions = (
        predictions != NO_TUMOR
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        binary_labels,
        binary_predictions,
        labels=[0, 1]
    ).ravel()

    return {
        "Sensitivity": tp / (tp + fn),
        "Specificity": tn / (tn + fp),
        "Accuracy": accuracy_score(
            labels, predictions
        ),
        "Macro F1": f1_score(
            labels,
            predictions,
            labels=range(len(CLASSES)),
            average="macro",
            zero_division=0
        ),
        "False Negatives": int(fn),
        "False Positives": int(fp)
    }


# ==========================================
# 7. LOAD AND EVALUATE BOTH MODELS
# ==========================================

model_files = {
    "Baseline": "brain_tumor_model.keras",
    "Fine-tuned": "brain_tumor_finetuned.keras"
}

all_results = []
original_results = []
curve_data = {}

for model_name, filename in model_files.items():

    print("\nEvaluating:", model_name)

    model = tf.keras.models.load_model(
        MODEL_DIR / filename,
        compile=False
    )

    probabilities = model.predict(
        dataset,
        verbose=1
    )

    tumor_scores = 1 - probabilities[:, NO_TUMOR]

    auc = roc_auc_score(
        binary_labels,
        tumor_scores
    )

    ap = average_precision_score(
        binary_labels,
        tumor_scores
    )

    print(f"Binary ROC-AUC: {auc:.4f}")
    print(f"Average precision: {ap:.4f}")

    curve_data[model_name] = {
        "scores": tumor_scores,
        "auc": auc,
        "ap": ap
    }

    # Original argmax decision

    original_predictions = np.argmax(
        probabilities,
        axis=1
    )

    original_metrics = calculate_metrics(
        original_predictions
    )

    original_results.append({
        "Model": model_name,
        **original_metrics
    })

    # Evaluate candidate thresholds

    thresholds = np.linspace(0.01, 0.99, 99)

    for threshold in thresholds:

        predictions = classify(
            probabilities,
            threshold
        )

        metrics = calculate_metrics(predictions)

        all_results.append({
            "Model": model_name,
            "Model File": filename,
            "Threshold": float(threshold),
            **metrics
        })

    del model

    tf.keras.backend.clear_session()

# ==========================================
# 8. SAVE THRESHOLD RESULTS
# ==========================================

results = pd.DataFrame(all_results)

results.to_csv(
    RESULTS_DIR / "threshold_comparison.csv",
    index=False
)

original_df = pd.DataFrame(original_results)

original_df.to_csv(
    RESULTS_DIR / "original_argmax_metrics.csv",
    index=False
)

print("\nORIGINAL ARGMAX PERFORMANCE")
print("=" * 65)
print(original_df.round(4).to_string(index=False))

# ==========================================
# 9. SELECT EXPERIMENTAL THRESHOLD
# ==========================================

eligible = results[
    (results["Sensitivity"] >= TARGET_SENSITIVITY)
    &
    (results["Specificity"] >= MIN_SPECIFICITY)
]

if not eligible.empty:

    best = eligible.sort_values(
        by=[
            "Macro F1",
            "Specificity",
            "Sensitivity"
        ],
        ascending=False
    ).iloc[0]

    status = "Experimental targets satisfied"

else:

    best = results.sort_values(
        by=[
            "Sensitivity",
            "Specificity",
            "Macro F1"
        ],
        ascending=False
    ).iloc[0]

    status = (
        "Targets not satisfied; "
        "fallback for analysis only"
    )

print("\nSELECTED EXPERIMENTAL CONFIGURATION")
print("=" * 65)

print(best.to_string())

print("\nStatus:", status)

# ==========================================
# 10. SAVE DECISION CONFIGURATION
# ==========================================

config = {
    "model_file": str(best["Model File"]),
    "tumor_threshold": float(best["Threshold"]),
    "validation_sensitivity": float(
        best["Sensitivity"]
    ),
    "validation_specificity": float(
        best["Specificity"]
    ),
    "validation_accuracy": float(
        best["Accuracy"]
    ),
    "validation_macro_f1": float(
        best["Macro F1"]
    ),
    "false_negatives": int(
        best["False Negatives"]
    ),
    "false_positives": int(
        best["False Positives"]
    ),
    "targets_satisfied": not eligible.empty,
    "selection_dataset": "Validation",
    "clinical_use": False,
    "status": status
}

with open(
    MODEL_DIR / "decision_config.json",
    "w"
) as file:

    json.dump(config, file, indent=4)

# ==========================================
# 11. SENSITIVITY-SPECIFICITY GRAPH
# ==========================================

plt.figure(figsize=(10, 6))

for model_name in model_files:

    subset = results[
        results["Model"] == model_name
    ]

    plt.plot(
        subset["Threshold"],
        subset["Sensitivity"],
        label=f"{model_name} Sensitivity"
    )

    plt.plot(
        subset["Threshold"],
        subset["Specificity"],
        linestyle="--",
        label=f"{model_name} Specificity"
    )

plt.axvline(
    best["Threshold"],
    color="gray",
    linestyle=":",
    label="Selected Threshold"
)

plt.title("BRAINVITA - Threshold Optimization")
plt.xlabel("Tumor Detection Threshold")
plt.ylabel("Metric")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "threshold_optimization.png",
    dpi=300
)

# ==========================================
# 12. BINARY ROC CURVE
# ==========================================

plt.figure(figsize=(8, 6))

for name, data in curve_data.items():

    fpr, tpr, _ = roc_curve(
        binary_labels,
        data["scores"]
    )

    plt.plot(
        fpr,
        tpr,
        label=f"{name} (AUC={data['auc']:.4f})"
    )

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    color="gray"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("BRAINVITA - Binary ROC Curve")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "binary_roc_curve.png",
    dpi=300
)

# ==========================================
# 13. PRECISION-RECALL CURVE
# ==========================================

plt.figure(figsize=(8, 6))

for name, data in curve_data.items():

    precision, recall, _ = precision_recall_curve(
        binary_labels,
        data["scores"]
    )

    plt.plot(
        recall,
        precision,
        label=f"{name} (AP={data['ap']:.4f})"
    )

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("BRAINVITA - Precision Recall Curve")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "precision_recall_curve.png",
    dpi=300
)

# ==========================================
# 14. FINAL SUMMARY
# ==========================================

print("\n" + "=" * 65)
print("THRESHOLD OPTIMIZATION COMPLETED")
print("=" * 65)

print(json.dumps(config, indent=4))

print("\nResults saved to:", RESULTS_DIR)

print(
    "\nDecision configuration saved to:",
    MODEL_DIR / "decision_config.json"
)

print("\nBoth original models remain unchanged.")

print("\nOpen http://127.0.0.1:8988")
print("Press Ctrl+C when finished.")

plt.show(block=True)
