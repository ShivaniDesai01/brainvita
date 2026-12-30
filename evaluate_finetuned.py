import os

os.environ["TF_FORCE_GPU_ALLOW_GROWTH"] = "true"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import tensorflow as tf

gpus = tf.config.list_physical_devices("GPU")

for gpu in gpus:
    tf.config.experimental.set_memory_growth(
        gpu, True
    )

print("Available GPUs:", gpus)

import json
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("WebAgg")

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_curve,
    auc,
    roc_auc_score
)

from sklearn.preprocessing import label_binarize

# ==========================================
# 1. CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parent

TEST_DIR = ROOT / "cleaned_dataset" / "Testing"
MODEL_DIR = ROOT / "model"

RESULTS_DIR = ROOT / "results" / "finetuned"

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

IMG_SIZE = 224
BATCH_SIZE = 16

EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp"
}

print("BRAINVITA - Model Evaluation")
print("=" * 55)

# ==========================================
# 2. LOAD CLASS NAMES
# ==========================================

with open(MODEL_DIR / "class_names.json") as file:
    CLASSES = json.load(file)

NUM_CLASSES = len(CLASSES)

print("\nClasses:", CLASSES)

# ==========================================
# 3. LOAD TRAINED MODEL
# ==========================================

model = tf.keras.models.load_model(
    MODEL_DIR / "brain_tumor_finetuned.keras"
)

print("\nModel loaded successfully!")

# ==========================================
# 4. LOAD TESTING DATASET
# ==========================================

paths = []
labels = []

for label, category in enumerate(CLASSES):

    folder = TEST_DIR / category

    if not folder.is_dir():
        raise FileNotFoundError(folder)

    files = sorted([
        file for file in folder.iterdir()
        if file.is_file()
        and file.suffix.lower() in EXTENSIONS
    ])

    print(f"{category}: {len(files)} images")

    for file in files:
        paths.append(str(file))
        labels.append(label)

paths = np.array(paths)
labels = np.array(labels)

print("\nTotal testing images:", len(paths))

if len(paths) != 1579:
    raise ValueError(
        "Unexpected testing dataset size. "
        "Verify that cleaned_dataset is being used."
    )

# ==========================================
# 5. IMAGE PREPROCESSING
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


test_dataset = tf.data.Dataset.from_tensor_slices(
    (paths, labels)
)

test_dataset = test_dataset.map(
    preprocess_image,
    num_parallel_calls=tf.data.AUTOTUNE
)

test_dataset = test_dataset.batch(BATCH_SIZE)

test_dataset = test_dataset.prefetch(
    tf.data.AUTOTUNE
)

# ==========================================
# 6. EVALUATE MODEL
# ==========================================

print("\nEvaluating model...\n")

test_loss, test_accuracy = model.evaluate(
    test_dataset,
    verbose=1
)

print("\nGenerating predictions...\n")

probabilities = model.predict(
    test_dataset,
    verbose=1
)

predictions = np.argmax(
    probabilities,
    axis=1
)

confidence = np.max(
    probabilities,
    axis=1
)

# ==========================================
# 7. CLASSIFICATION REPORT
# ==========================================

report = classification_report(
    labels,
    predictions,
    labels=range(NUM_CLASSES),
    target_names=CLASSES,
    digits=4,
    zero_division=0
)

report_dict = classification_report(
    labels,
    predictions,
    labels=range(NUM_CLASSES),
    target_names=CLASSES,
    output_dict=True,
    zero_division=0
)

print("\nCLASSIFICATION REPORT")
print("=" * 55)
print(report)

pd.DataFrame(report_dict).transpose().to_csv(
    RESULTS_DIR / "classification_report.csv"
)

# ==========================================
# 8. CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(
    labels,
    predictions,
    labels=range(NUM_CLASSES)
)

plt.figure(figsize=(8, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=CLASSES,
    yticklabels=CLASSES
)

plt.title("BRAINVITA - Confusion Matrix")
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

# ==========================================
# 9. CLASS-WISE SPECIFICITY
# ==========================================

specificity = {}

for i, category in enumerate(CLASSES):

    tp = cm[i, i]

    fp = cm[:, i].sum() - tp

    fn = cm[i, :].sum() - tp

    tn = cm.sum() - tp - fp - fn

    specificity[category] = (
        tn / (tn + fp)
        if (tn + fp) > 0
        else 0
    )

print("\nClass-wise specificity:")

for category, score in specificity.items():

    print(f"{category}: {score * 100:.2f}%")

# ==========================================
# 10. CLASS-WISE PERFORMANCE GRAPH
# ==========================================

metrics_df = pd.DataFrame({

    "Precision": [
        report_dict[c]["precision"]
        for c in CLASSES
    ],

    "Recall": [
        report_dict[c]["recall"]
        for c in CLASSES
    ],

    "F1-score": [
        report_dict[c]["f1-score"]
        for c in CLASSES
    ],

    "Specificity": [
        specificity[c]
        for c in CLASSES
    ]

}, index=CLASSES)

metrics_df.to_csv(
    RESULTS_DIR / "class_metrics.csv"
)

metrics_df.plot(
    kind="bar",
    figsize=(10, 6)
)

plt.title("BRAINVITA - Class-wise Performance")
plt.ylabel("Metric Score")
plt.xlabel("Tumor Category")
plt.ylim(0, 1.05)
plt.xticks(rotation=0)
plt.legend(loc="lower right")
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "class_performance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ==========================================
# 11. MULTICLASS ROC CURVES
# ==========================================

binary_labels = label_binarize(
    labels,
    classes=range(NUM_CLASSES)
)

plt.figure(figsize=(9, 7))

for i, category in enumerate(CLASSES):

    fpr, tpr, _ = roc_curve(
        binary_labels[:, i],
        probabilities[:, i]
    )

    roc_auc = auc(fpr, tpr)

    plt.plot(
        fpr,
        tpr,
        label=f"{category} (AUC = {roc_auc:.3f})"
    )

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    color="gray"
)

plt.title("BRAINVITA - ROC Curves")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend(loc="lower right")
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "roc_curves.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

macro_auc = roc_auc_score(
    labels,
    probabilities,
    multi_class="ovr",
    average="macro"
)

# ==========================================
# 12. TUMOR DETECTION ANALYSIS
# ==========================================

no_tumor_index = CLASSES.index("notumor")

actual_tumor = labels != no_tumor_index

predicted_tumor = predictions != no_tumor_index

binary_cm = confusion_matrix(
    actual_tumor,
    predicted_tumor,
    labels=[False, True]
)

tn, fp, fn, tp = binary_cm.ravel()

sensitivity = tp / (tp + fn)

binary_specificity = tn / (tn + fp)

print("\nTUMOR DETECTION PERFORMANCE")
print("=" * 55)

print("True positives:", tp)
print("True negatives:", tn)
print("False positives:", fp)
print("False negatives:", fn)

print(
    f"Tumor detection sensitivity: "
    f"{sensitivity * 100:.2f}%"
)

print(
    f"Tumor detection specificity: "
    f"{binary_specificity * 100:.2f}%"
)

plt.figure(figsize=(7, 5))

sns.heatmap(
    binary_cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["No Tumor", "Tumor"],
    yticklabels=["No Tumor", "Tumor"]
)

plt.title("BRAINVITA - Tumor Detection Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "tumor_detection_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

# ==========================================
# 13. SAVE INDIVIDUAL PREDICTIONS
# ==========================================

predictions_df = pd.DataFrame({

    "Image": paths,

    "Actual": [
        CLASSES[i] for i in labels
    ],

    "Predicted": [
        CLASSES[i] for i in predictions
    ],

    "Confidence": confidence,

    "Correct": labels == predictions

})

predictions_df.to_csv(
    RESULTS_DIR / "test_predictions.csv",
    index=False
)

predictions_df[
    predictions_df["Correct"] == False
].to_csv(
    RESULTS_DIR / "misclassified_images.csv",
    index=False
)

# ==========================================
# 14. FINAL EVALUATION SUMMARY
# ==========================================

summary = f"""
BRAINVITA - FINAL MODEL EVALUATION
=======================================================

Testing images: {len(labels)}

Test accuracy: {test_accuracy * 100:.2f}%
Test loss: {test_loss:.4f}

Macro precision: {report_dict['macro avg']['precision'] * 100:.2f}%
Macro recall: {report_dict['macro avg']['recall'] * 100:.2f}%
Macro F1-score: {report_dict['macro avg']['f1-score'] * 100:.2f}%

Weighted F1-score: {report_dict['weighted avg']['f1-score'] * 100:.2f}%

Macro ROC-AUC: {macro_auc:.4f}

Correct classifications: {np.sum(labels == predictions)}
Incorrect classifications: {np.sum(labels != predictions)}

Tumor detection sensitivity: {sensitivity * 100:.2f}%
Tumor detection specificity: {binary_specificity * 100:.2f}%

Tumor images incorrectly classified as no tumor: {fn}
No-tumor images incorrectly classified as tumor: {fp}

CLASSIFICATION REPORT
=======================================================

{report}

"""

print(summary)

with open(
    RESULTS_DIR / "evaluation_summary.txt",
    "w",
    encoding="utf-8"
) as file:

    file.write(summary)

print("\nAll evaluation results saved to:")
print(RESULTS_DIR)

print("\nModel evaluation completed successfully!")

plt.show(block=True)
