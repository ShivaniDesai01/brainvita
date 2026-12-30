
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

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("WebAgg")

matplotlib.rcParams["webagg.address"] = "127.0.0.1"
matplotlib.rcParams["webagg.port"] = 8988
matplotlib.rcParams["webagg.open_in_browser"] = False

import matplotlib.pyplot as plt

from tensorflow.keras import layers
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau,
    CSVLogger,
    TerminateOnNaN
)

from sklearn.metrics import (
    classification_report,
    confusion_matrix
)

# ==========================================
# 1. CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parent

MODEL_DIR = ROOT / "model"
RESULTS_DIR = ROOT / "results"

RESULTS_DIR.mkdir(exist_ok=True)

BASELINE_MODEL = (
    MODEL_DIR / "brain_tumor_model.keras"
)

FINETUNED_MODEL = (
    MODEL_DIR / "brain_tumor_finetuned.keras"
)

IMG_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 20
SEED = 42

UNFREEZE_LAYERS = 30
LEARNING_RATE = 0.00001

tf.keras.utils.set_random_seed(SEED)

print("\nBRAINVITA - Model Fine-Tuning")
print("=" * 55)

# ==========================================
# 2. LOAD CLASS NAMES
# ==========================================

with open(
    MODEL_DIR / "class_names.json"
) as file:

    CLASSES = json.load(file)

print("\nClasses:", CLASSES)

# ==========================================
# 3. RESTORE ORIGINAL DATASET SPLIT
# ==========================================

split_df = pd.read_csv(
    MODEL_DIR / "dataset_split.csv"
)

train_df = split_df[
    split_df["split"] == "Training"
]

val_df = split_df[
    split_df["split"] == "Validation"
]

train_paths = train_df[
    "image_path"
].astype(str).to_numpy()

train_labels = train_df[
    "label"
].to_numpy(dtype=np.int32)

val_paths = val_df[
    "image_path"
].astype(str).to_numpy()

val_labels = val_df[
    "label"
].to_numpy(dtype=np.int32)

print("\nRestored dataset split:")

print("Training images:", len(train_paths))
print("Validation images:", len(val_paths))

if len(train_paths) != 4239:
    raise ValueError("Unexpected training split size.")

if len(val_paths) != 1060:
    raise ValueError("Unexpected validation split size.")

if set(train_paths) & set(val_paths):
    raise ValueError("Overlapping dataset paths.")

for path in np.concatenate([
    train_paths, val_paths
]):
    if not Path(path).is_file():
        raise FileNotFoundError(path)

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


# ==========================================
# 5. CREATE TENSORFLOW DATASETS
# ==========================================

def create_dataset(
    paths, labels, training=False
):

    dataset = tf.data.Dataset.from_tensor_slices(
        (paths, labels)
    )

    if training:

        dataset = dataset.shuffle(
            buffer_size=len(paths),
            seed=SEED,
            reshuffle_each_iteration=True
        )

    dataset = dataset.map(
        preprocess_image,
        num_parallel_calls=tf.data.AUTOTUNE
    )

    dataset = dataset.batch(BATCH_SIZE)

    dataset = dataset.prefetch(
        tf.data.AUTOTUNE
    )

    return dataset


train_dataset = create_dataset(
    train_paths,
    train_labels,
    training=True
)

val_dataset = create_dataset(
    val_paths,
    val_labels
)

# ==========================================
# 6. LOAD BASELINE MODEL
# ==========================================

model = tf.keras.models.load_model(
    BASELINE_MODEL
)

print("\nBaseline model loaded successfully!")

# ==========================================
# 7. BASELINE VALIDATION PERFORMANCE
# ==========================================

print("\nEvaluating baseline validation performance...")

baseline_metrics = model.evaluate(
    val_dataset,
    verbose=1,
    return_dict=True
)

baseline_loss = baseline_metrics["loss"]
baseline_accuracy = baseline_metrics["accuracy"]

baseline_probs = model.predict(
    val_dataset,
    verbose=0
)

baseline_predictions = np.argmax(
    baseline_probs,
    axis=1
)

print(
    f"\nBaseline validation accuracy: "
    f"{baseline_accuracy * 100:.2f}%"
)

print(
    f"Baseline validation loss: "
    f"{baseline_loss:.4f}"
)

# ==========================================
# 8. LOCATE EFFICIENTNETB0
# ==========================================

base_model = None

for layer in model.layers:

    if (
        isinstance(layer, tf.keras.Model)
        and "efficientnet" in layer.name.lower()
    ):

        base_model = layer
        break

if base_model is None:

    raise ValueError(
        "EfficientNet base model not found."
    )

print("\nBase model:", base_model.name)

print(
    "Total base model layers:",
    len(base_model.layers)
)

# ==========================================
# 9. SELECTIVELY UNFREEZE LAYERS
# ==========================================

base_model.trainable = True

# Freeze all layers first

for layer in base_model.layers:

    layer.trainable = False

# Unfreeze the final 30 layers,
# except batch normalization layers

for layer in base_model.layers[
    -UNFREEZE_LAYERS:
]:

    if not isinstance(
        layer,
        layers.BatchNormalization
    ):

        layer.trainable = True

trainable_layers = [
    layer.name
    for layer in base_model.layers
    if layer.trainable
]

print("\nUnfrozen base model layers:")

for name in trainable_layers:

    print(name)

print(
    "\nTotal unfrozen base layers:",
    len(trainable_layers)
)

# ==========================================
# 10. RECOMPILE MODEL
# ==========================================

model.compile(

    optimizer=tf.keras.optimizers.Adam(
        learning_rate=LEARNING_RATE
    ),

    loss="sparse_categorical_crossentropy",

    metrics=["accuracy"]
)

model.summary()

# ==========================================
# 11. FINE-TUNING CALLBACKS
# ==========================================

callbacks = [

    EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True,
        verbose=1
    ),

    ModelCheckpoint(
        filepath=str(FINETUNED_MODEL),
        monitor="val_loss",
        mode="min",
        save_best_only=True,
        verbose=1
    ),

    ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=2,
        min_lr=0.0000001,
        verbose=1
    ),

    CSVLogger(
        str(
            MODEL_DIR /
            "finetuning_history.csv"
        )
    ),

    TerminateOnNaN()
]

# ==========================================
# 12. START FINE-TUNING
# ==========================================

print("\nStarting model fine-tuning...\n")

history = model.fit(

    train_dataset,

    validation_data=val_dataset,

    epochs=EPOCHS,

    callbacks=callbacks
)

# ==========================================
# 13. LOAD BEST FINE-TUNED CHECKPOINT
# ==========================================

best_model = tf.keras.models.load_model(
    FINETUNED_MODEL
)

print("\nBest fine-tuned model loaded!")

# ==========================================
# 14. VALIDATION EVALUATION
# ==========================================

finetuned_metrics = best_model.evaluate(
    val_dataset,
    verbose=1,
    return_dict=True
)

finetuned_loss = finetuned_metrics["loss"]

finetuned_accuracy = (
    finetuned_metrics["accuracy"]
)

finetuned_probs = best_model.predict(
    val_dataset,
    verbose=1
)

finetuned_predictions = np.argmax(
    finetuned_probs,
    axis=1
)

# ==========================================
# 15. COMPARE CLASSIFICATION REPORTS
# ==========================================

baseline_report = classification_report(

    val_labels,
    baseline_predictions,

    labels=range(len(CLASSES)),
    target_names=CLASSES,

    output_dict=True,
    zero_division=0
)

finetuned_report = classification_report(

    val_labels,
    finetuned_predictions,

    labels=range(len(CLASSES)),
    target_names=CLASSES,

    output_dict=True,
    zero_division=0
)

print("\nFINE-TUNED CLASSIFICATION REPORT")

print("=" * 55)

print(
    classification_report(

        val_labels,
        finetuned_predictions,

        labels=range(len(CLASSES)),
        target_names=CLASSES,

        digits=4,
        zero_division=0
    )
)

pd.DataFrame(
    baseline_report
).transpose().to_csv(
    RESULTS_DIR /
    "baseline_validation_report.csv"
)

pd.DataFrame(
    finetuned_report
).transpose().to_csv(
    RESULTS_DIR /
    "finetuned_validation_report.csv"
)

# ==========================================
# 16. TUMOR DETECTION METRICS
# ==========================================

def tumor_metrics(actual, predicted):

    no_tumor = CLASSES.index("notumor")

    actual_binary = actual != no_tumor

    predicted_binary = predicted != no_tumor

    cm = confusion_matrix(

        actual_binary,
        predicted_binary,

        labels=[False, True]
    )

    tn, fp, fn, tp = cm.ravel()

    return {

        "Sensitivity": tp / (tp + fn),

        "Specificity": tn / (tn + fp),

        "False Negatives": int(fn),

        "False Positives": int(fp)
    }


baseline_tumor = tumor_metrics(
    val_labels,
    baseline_predictions
)

finetuned_tumor = tumor_metrics(
    val_labels,
    finetuned_predictions
)

# ==========================================
# 17. PERFORMANCE COMPARISON
# ==========================================

comparison = pd.DataFrame({

    "Metric": [

        "Validation Accuracy (%)",
        "Validation Loss",
        "Macro Precision (%)",
        "Macro Recall (%)",
        "Macro F1-score (%)",
        "Glioma Recall (%)",
        "Meningioma Recall (%)",
        "Tumor Sensitivity (%)",
        "Tumor Specificity (%)",
        "False Negatives",
        "False Positives"
    ],

    "Baseline": [

        baseline_accuracy * 100,

        baseline_loss,

        baseline_report[
            "macro avg"
        ]["precision"] * 100,

        baseline_report[
            "macro avg"
        ]["recall"] * 100,

        baseline_report[
            "macro avg"
        ]["f1-score"] * 100,

        baseline_report[
            "glioma"
        ]["recall"] * 100,

        baseline_report[
            "meningioma"
        ]["recall"] * 100,

        baseline_tumor[
            "Sensitivity"
        ] * 100,

        baseline_tumor[
            "Specificity"
        ] * 100,

        baseline_tumor[
            "False Negatives"
        ],

        baseline_tumor[
            "False Positives"
        ]
    ],

    "Fine-tuned": [

        finetuned_accuracy * 100,

        finetuned_loss,

        finetuned_report[
            "macro avg"
        ]["precision"] * 100,

        finetuned_report[
            "macro avg"
        ]["recall"] * 100,

        finetuned_report[
            "macro avg"
        ]["f1-score"] * 100,

        finetuned_report[
            "glioma"
        ]["recall"] * 100,

        finetuned_report[
            "meningioma"
        ]["recall"] * 100,

        finetuned_tumor[
            "Sensitivity"
        ] * 100,

        finetuned_tumor[
            "Specificity"
        ] * 100,

        finetuned_tumor[
            "False Negatives"
        ],

        finetuned_tumor[
            "False Positives"
        ]
    ]
})

comparison["Change"] = (
    comparison["Fine-tuned"]
    - comparison["Baseline"]
)

comparison.to_csv(

    RESULTS_DIR /
    "model_comparison.csv",

    index=False
)

print("\nMODEL PERFORMANCE COMPARISON")

print("=" * 75)

print(
    comparison.round(4).to_string(
        index=False
    )
)

# ==========================================
# 18. ACCURACY GRAPH
# ==========================================

epochs = range(
    1,
    len(history.history["accuracy"]) + 1
)

plt.figure(figsize=(10, 6))

plt.plot(

    epochs,
    history.history["accuracy"],

    marker="o",
    label="Training Accuracy"
)

plt.plot(

    epochs,
    history.history["val_accuracy"],

    marker="o",
    label="Validation Accuracy"
)

plt.axhline(

    y=baseline_accuracy,

    linestyle="--",
    color="gray",

    label="Baseline Validation Accuracy"
)

plt.title("BRAINVITA - Fine-Tuning Accuracy")
plt.xlabel("Fine-Tuning Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(

    MODEL_DIR /
    "finetuning_accuracy.png",

    dpi=300,
    bbox_inches="tight"
)

# ==========================================
# 19. LOSS GRAPH
# ==========================================

plt.figure(figsize=(10, 6))

plt.plot(

    epochs,
    history.history["loss"],

    marker="o",
    label="Training Loss"
)

plt.plot(

    epochs,
    history.history["val_loss"],

    marker="o",
    label="Validation Loss"
)

plt.axhline(

    y=baseline_loss,

    linestyle="--",
    color="gray",

    label="Baseline Validation Loss"
)

plt.title("BRAINVITA - Fine-Tuning Loss")
plt.xlabel("Fine-Tuning Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(

    MODEL_DIR /
    "finetuning_loss.png",

    dpi=300,
    bbox_inches="tight"
)

# ==========================================
# 20. CLASS-WISE RECALL COMPARISON
# ==========================================

x = np.arange(len(CLASSES))

width = 0.35

baseline_recall = [

    baseline_report[c]["recall"] * 100

    for c in CLASSES
]

finetuned_recall = [

    finetuned_report[c]["recall"] * 100

    for c in CLASSES
]

plt.figure(figsize=(10, 6))

plt.bar(

    x - width / 2,
    baseline_recall,

    width,
    label="Baseline"
)

plt.bar(

    x + width / 2,
    finetuned_recall,

    width,
    label="Fine-tuned"
)

plt.xticks(x, CLASSES)
plt.ylim(0, 105)
plt.ylabel("Recall (%)")
plt.title("BRAINVITA - Class-wise Recall Comparison")
plt.legend()
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(

    RESULTS_DIR /
    "recall_comparison.png",

    dpi=300,
    bbox_inches="tight"
)

# ==========================================
# 21. FINAL SUMMARY
# ==========================================

best_epoch = int(
    np.argmin(history.history["val_loss"])
) + 1

accuracy_change = (
    finetuned_accuracy
    - baseline_accuracy
) * 100

summary = f"""
BRAINVITA - FINE-TUNING COMPLETED
=======================================================

Best fine-tuning epoch: {best_epoch}

Baseline validation accuracy:
{baseline_accuracy * 100:.2f}%

Fine-tuned validation accuracy:
{finetuned_accuracy * 100:.2f}%

Accuracy change:
{accuracy_change:+.2f} percentage points

Baseline validation loss:
{baseline_loss:.4f}

Fine-tuned validation loss:
{finetuned_loss:.4f}

MODEL COMPARISON
=======================================================

{comparison.round(4).to_string(index=False)}

Fine-tuned model saved to:
{FINETUNED_MODEL}

Original baseline model preserved at:
{BASELINE_MODEL}
"""

print(summary)

with open(

    RESULTS_DIR /
    "finetuning_summary.txt",

    "w",
    encoding="utf-8"

) as file:

    file.write(summary)

print("\nAll graphs saved successfully.")

print("\nOpen the WebAgg URL in your browser.")
print("Press Ctrl+C when finished viewing graphs.")

plt.show(block=True)
