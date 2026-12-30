import os

os.environ["TF_FORCE_GPU_ALLOW_GROWTH"] = "true"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import tensorflow as tf

gpus = tf.config.list_physical_devices("GPU")

for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)

print("Available GPUs:", gpus)

import json
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("WebAgg")

import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from tensorflow.keras import layers, models
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau,
    CSVLogger
)

# ==========================================
# 1. CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parent

DATASET = ROOT / "cleaned_dataset"
MODEL_DIR = ROOT / "model"

MODEL_DIR.mkdir(exist_ok=True)

IMG_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 15
SEED = 42

CLASSES = [
    "glioma",
    "meningioma",
    "notumor",
    "pituitary"
]

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

tf.keras.utils.set_random_seed(SEED)

print("\nBRAINVITA - AI Model Training")
print("=" * 55)

# ==========================================
# 2. LOAD IMAGE PATHS AND LABELS
# ==========================================

def load_image_paths(folder):

    paths = []
    labels = []

    for label, category in enumerate(CLASSES):

        class_folder = folder / category

        if not class_folder.is_dir():
            raise FileNotFoundError(class_folder)

        files = sorted([
            file for file in class_folder.iterdir()
            if file.is_file()
            and file.suffix.lower() in EXTENSIONS
        ])

        for file in files:

            paths.append(str(file))
            labels.append(label)

    return np.array(paths), np.array(labels)


all_paths, all_labels = load_image_paths(
    DATASET / "Training"
)

# ==========================================
# 3. STRATIFIED TRAINING-VALIDATION SPLIT
# ==========================================

train_paths, val_paths, train_labels, val_labels = (
    train_test_split(
        all_paths,
        all_labels,
        test_size=0.20,
        random_state=SEED,
        stratify=all_labels
    )
)

print("\nDataset allocation:")

print("Training images:", len(train_paths))
print("Validation images:", len(val_paths))

print("\nTraining class distribution:")

for label, count in sorted(
    Counter(train_labels).items()
):
    print(CLASSES[label], ":", count)

print("\nValidation class distribution:")

for label, count in sorted(
    Counter(val_labels).items()
):
    print(CLASSES[label], ":", count)

# Save split information for reproducibility

split_df = pd.DataFrame({
    "image_path": np.concatenate([
        train_paths, val_paths
    ]),
    "label": np.concatenate([
        train_labels, val_labels
    ]),
    "split": (
        ["Training"] * len(train_paths)
        + ["Validation"] * len(val_paths)
    )
})

split_df.to_csv(
    MODEL_DIR / "dataset_split.csv",
    index=False
)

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

    # Preserve the original aspect ratio
    image = tf.image.resize_with_pad(
        image,
        IMG_SIZE,
        IMG_SIZE
    )

    image = tf.cast(image, tf.float32)

    # EfficientNet already includes rescaling.
    # Keep pixel values in the range 0-255.

    return image, label


# ==========================================
# 5. CREATE TENSORFLOW DATASETS
# ==========================================

def create_dataset(paths, labels, training=False):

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
# 6. DATA AUGMENTATION
# ==========================================

augmentation = tf.keras.Sequential([
    layers.RandomRotation(
        0.04,
        fill_mode="constant"
    ),

    layers.RandomZoom(
        0.08,
        fill_mode="constant"
    ),

    layers.RandomTranslation(
        0.05,
        0.05,
        fill_mode="constant"
    )

], name="data_augmentation")

# ==========================================
# 7. BUILD EFFICIENTNETB0 MODEL
# ==========================================

base_model = EfficientNetB0(
    include_top=False,
    weights="imagenet",
    input_shape=(IMG_SIZE, IMG_SIZE, 3)
)

# Freeze pretrained layers

base_model.trainable = False

inputs = layers.Input(
    shape=(IMG_SIZE, IMG_SIZE, 3)
)

x = augmentation(inputs)

x = base_model(
    x,
    training=False
)

x = layers.GlobalAveragePooling2D()(x)

x = layers.Dropout(0.3)(x)

outputs = layers.Dense(
    len(CLASSES),
    activation="softmax"
)(x)

model = models.Model(
    inputs,
    outputs,
    name="BRAINVITA"
)

# ==========================================
# 8. COMPILE MODEL
# ==========================================

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),

    loss="sparse_categorical_crossentropy",

    metrics=["accuracy"]
)

model.summary()

# ==========================================
# 9. TRAINING CALLBACKS
# ==========================================

callbacks = [

    EarlyStopping(
        monitor="val_loss",
        patience=4,
        restore_best_weights=True,
        verbose=1
    ),

    ModelCheckpoint(
        filepath=str(
            MODEL_DIR / "brain_tumor_model.keras"
        ),
        monitor="val_loss",
        save_best_only=True,
        verbose=1
    ),

    ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=2,
        min_lr=0.000001,
        verbose=1
    ),

    CSVLogger(
        str(MODEL_DIR / "training_history.csv")
    )
]

# Save class labels

with open(
    MODEL_DIR / "class_names.json",
    "w"
) as file:

    json.dump(CLASSES, file, indent=4)

# ==========================================
# 10. TRAIN THE MODEL
# ==========================================

print("\nStarting model training...\n")

history = model.fit(
    train_dataset,
    validation_data=val_dataset,
    epochs=EPOCHS,
    callbacks=callbacks
)

# ==========================================
# 11. ACCURACY GRAPH
# ==========================================

plt.figure(figsize=(9, 5))

plt.plot(
    history.history["accuracy"],
    marker="o",
    label="Training Accuracy"
)

plt.plot(
    history.history["val_accuracy"],
    marker="o",
    label="Validation Accuracy"
)

plt.title("BRAINVITA - Model Accuracy")
plt.xlabel("Epoch Index")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    MODEL_DIR / "accuracy_graph.png",
    dpi=200
)

# ==========================================
# 12. LOSS GRAPH
# ==========================================

plt.figure(figsize=(9, 5))

plt.plot(
    history.history["loss"],
    marker="o",
    label="Training Loss"
)

plt.plot(
    history.history["val_loss"],
    marker="o",
    label="Validation Loss"
)

plt.title("BRAINVITA - Model Loss")
plt.xlabel("Epoch Index")
plt.ylabel("Loss")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    MODEL_DIR / "loss_graph.png",
    dpi=200
)

# ==========================================
# 13. TRAINING SUMMARY
# ==========================================

best_epoch = int(
    np.argmin(history.history["val_loss"])
)

print("\n" + "=" * 55)
print("BRAINVITA - TRAINING COMPLETED")
print("=" * 55)

print("Best epoch:", best_epoch + 1)

print(
    "Training accuracy at best epoch:",
    round(
        history.history["accuracy"][best_epoch]
        * 100, 2
    ),
    "%"
)

print(
    "Validation accuracy at best epoch:",
    round(
        history.history["val_accuracy"][best_epoch]
        * 100, 2
    ),
    "%"
)

print(
    "Best validation loss:",
    round(
        history.history["val_loss"][best_epoch],
        4
    )
)

print("\nTrained model saved to:")
print(MODEL_DIR / "brain_tumor_model.keras")

print("\nTraining graphs saved successfully.")
print("Model training completed!")

plt.show(block=True)
