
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
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score
)

# ==========================================
# 1. CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parent

MODEL_DIR = ROOT / "model"
DATASET = ROOT / "cleaned_dataset" / "Testing"
RESULTS = ROOT / "results" / "final"

RESULTS.mkdir(parents=True, exist_ok=True)

IMG_SIZE = 224
BATCH_SIZE = 16

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

with open(MODEL_DIR / "class_names.json") as file:
    CLASSES = json.load(file)

with open(MODEL_DIR / "decision_config.json") as file:
    config = json.load(file)

THRESHOLD = config["tumor_threshold"]

NO_TUMOR = CLASSES.index("notumor")

TUMOR_CLASSES = np.array([
    i for i in range(len(CLASSES))
    if i != NO_TUMOR
])

print("\nBRAINVITA - Final Model Evaluation")
print("=" * 65)

print("Selected model:", config["model_file"])
print("Selected threshold:", round(THRESHOLD, 2))
print("Classes:", CLASSES)

# ==========================================
# 2. LOAD TESTING DATASET
# ==========================================

paths = []
labels = []

for label, category in enumerate(CLASSES):

    files = sorted([
        file for file in (DATASET / category).iterdir()
        if file.is_file()
        and file.suffix.lower() in EXTENSIONS
    ])

    print(f"{category}: {len(files)} images")

    for file in files:
        paths.append(str(file))
        labels.append(label)

paths = np.array(paths)
labels = np.array(labels, dtype=np.int32)

binary_labels = (labels != NO_TUMOR).astype(int)

print("\nTotal testing images:", len(paths))

# ==========================================
# 3. IMAGE PREPROCESSING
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
# 4. GENERATE MODEL PREDICTIONS
# ==========================================

def predict_model(filename):

    print("\nLoading:", filename)

    model = tf.keras.models.load_model(
        MODEL_DIR / filename,
        compile=False
    )

    probabilities = model.predict(
        dataset,
        verbose=1
    )

    del model
    tf.keras.backend.clear_session()

    return probabilities


baseline_probs = predict_model(
    "brain_tumor_model.keras"
)

finetuned_probs = predict_model(
    "brain_tumor_finetuned.keras"
)

if config["model_file"] == "brain_tumor_model.keras":
    selected_probs = baseline_probs

elif config["model_file"] == "brain_tumor_finetuned.keras":
    selected_probs = finetuned_probs

else:
    selected_probs = predict_model(
        config["model_file"]
    )

# ==========================================
# 5. DECISION RULES
# ==========================================

baseline_predictions = np.argmax(
    baseline_probs, axis=1
)

finetuned_predictions = np.argmax(
    finetuned_probs, axis=1
)

tumor_scores = 1 - selected_probs[:, NO_TUMOR]

best_tumor_classes = TUMOR_CLASSES[
    np.argmax(
        selected_probs[:, TUMOR_CLASSES],
        axis=1
    )
]

final_predictions = np.where(
    tumor_scores >= THRESHOLD,
    best_tumor_classes,
    NO_TUMOR
)

# ==========================================
# 6. CALCULATE PERFORMANCE METRICS
# ==========================================

def evaluate(name, predictions, probabilities):

    binary_predictions = (
        predictions != NO_TUMOR
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        binary_labels,
        binary_predictions,
        labels=[0, 1]
    ).ravel()

    return {
        "Model": name,

        "Accuracy (%)": accuracy_score(
            labels, predictions
        ) * 100,

        "Macro Precision (%)": precision_score(
            labels, predictions,
            average="macro",
            zero_division=0
        ) * 100,

        "Macro Recall (%)": recall_score(
            labels, predictions,
            average="macro",
            zero_division=0
        ) * 100,

        "Macro F1 (%)": f1_score(
            labels, predictions,
            average="macro",
            zero_division=0
        ) * 100,

        "Binary Accuracy (%)": accuracy_score(
            binary_labels,
            binary_predictions
        ) * 100,

        "Sensitivity (%)": tp / (tp + fn) * 100,

        "Specificity (%)": tn / (tn + fp) * 100,

        "Binary ROC-AUC": roc_auc_score(
            binary_labels,
            1 - probabilities[:, NO_TUMOR]
        ),

        "True Positives": int(tp),
        "True Negatives": int(tn),
        "False Positives": int(fp),
        "False Negatives": int(fn),

        "Correct Classifications": int(
            np.sum(labels == predictions)
        ),

        "Incorrect Classifications": int(
            np.sum(labels != predictions)
        )
    }


comparison = pd.DataFrame([

    evaluate(
        "Baseline",
        baseline_predictions,
        baseline_probs
    ),

    evaluate(
        "Fine-tuned",
        finetuned_predictions,
        finetuned_probs
    ),

    evaluate(
        "Threshold Optimized",
        final_predictions,
        selected_probs
    )
])

comparison.to_csv(
    RESULTS / "final_model_comparison.csv",
    index=False
)

print("\nFINAL MODEL COMPARISON")
print("=" * 65)

print(
    comparison.set_index("Model")
    .transpose()
    .round(4)
    .to_string()
)

# ==========================================
# 7. FINAL CLASSIFICATION REPORT
# ==========================================

report = classification_report(
    labels,
    final_predictions,
    labels=list(range(len(CLASSES))),
    target_names=CLASSES,
    digits=4,
    zero_division=0
)

print("\nFINAL CLASSIFICATION REPORT")
print("=" * 65)
print(report)

with open(
    RESULTS / "classification_report.txt",
    "w"
) as file:
    file.write(report)

# ==========================================
# 8. MULTICLASS CONFUSION MATRIX
# ==========================================

matrix = confusion_matrix(
    labels,
    final_predictions,
    labels=list(range(len(CLASSES)))
)

plt.figure(figsize=(8, 6))

sns.heatmap(
    matrix,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=CLASSES,
    yticklabels=CLASSES
)

plt.title("BRAINVITA - Final Confusion Matrix")
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.tight_layout()

plt.savefig(
    RESULTS / "final_confusion_matrix.png",
    dpi=300
)

# ==========================================
# 9. BINARY CONFUSION MATRIX
# ==========================================

binary_predictions = (
    final_predictions != NO_TUMOR
).astype(int)

binary_matrix = confusion_matrix(
    binary_labels,
    binary_predictions,
    labels=[0, 1]
)

plt.figure(figsize=(7, 6))

sns.heatmap(
    binary_matrix,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["No Tumor", "Tumor"],
    yticklabels=["No Tumor", "Tumor"]
)

plt.title("BRAINVITA - Final Tumor Detection")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()

plt.savefig(
    RESULTS / "final_tumor_detection.png",
    dpi=300
)

# ==========================================
# 10. MODEL COMPARISON GRAPH
# ==========================================

metrics = [
    "Accuracy (%)",
    "Macro F1 (%)",
    "Sensitivity (%)",
    "Specificity (%)"
]

comparison.set_index("Model")[metrics].T.plot(
    kind="bar",
    figsize=(11, 6),
    rot=0
)

plt.title("BRAINVITA - Model Performance Comparison")
plt.ylabel("Percentage")
plt.ylim(0, 105)
plt.grid(axis="y", alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    RESULTS / "final_model_comparison.png",
    dpi=300
)

# ==========================================
# 11. FALSE NEGATIVE COMPARISON
# ==========================================

plt.figure(figsize=(8, 5))

bars = plt.bar(
    comparison["Model"],
    comparison["False Negatives"],
    color=["steelblue", "orange", "seagreen"]
)

plt.bar_label(bars)

plt.title("BRAINVITA - Missed Tumor Comparison")
plt.ylabel("False Negatives")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    RESULTS / "false_negative_comparison.png",
    dpi=300
)

# ==========================================
# 12. SAVE INDIVIDUAL PREDICTIONS
# ==========================================

prediction_df = pd.DataFrame({
    "Image": paths,
    "Actual Class": np.array(CLASSES)[labels],
    "Baseline Prediction":
        np.array(CLASSES)[baseline_predictions],
    "Fine-tuned Prediction":
        np.array(CLASSES)[finetuned_predictions],
    "Final Prediction":
        np.array(CLASSES)[final_predictions],
    "Tumor Score": tumor_scores,
    "Correct": labels == final_predictions
})

for i, category in enumerate(CLASSES):

    prediction_df[f"Score_{category}"] = (
        selected_probs[:, i]
    )

prediction_df.to_csv(
    RESULTS / "individual_predictions.csv",
    index=False
)

# Save missed tumor cases separately

missed_tumors = prediction_df[
    (labels != NO_TUMOR)
    &
    (final_predictions == NO_TUMOR)
]

missed_tumors.to_csv(
    RESULTS / "missed_tumors.csv",
    index=False
)

# ==========================================
# 13. SAVE FINAL METRICS
# ==========================================

final_metrics = comparison.iloc[-1].to_dict()

final_metrics["Threshold"] = float(THRESHOLD)
final_metrics["Testing Images"] = len(paths)
final_metrics["Clinical Use"] = False

with open(
    RESULTS / "final_metrics.json",
    "w"
) as file:

    json.dump(
        final_metrics,
        file,
        indent=4
    )

# ==========================================
# 14. FINAL SUMMARY
# ==========================================

print("\n" + "=" * 65)
print("BRAINVITA - FINAL EVALUATION COMPLETED")
print("=" * 65)

print(json.dumps(final_metrics, indent=4))

print("\nResults saved to:")
print(RESULTS)

print("\nModel weights and threshold remain unchanged.")

print("\nOpen http://127.0.0.1:8988")
print("Press Ctrl+C when finished viewing graphs.")

plt.show(block=True)
