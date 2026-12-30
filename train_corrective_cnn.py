import os
import gc
import json
import time
import argparse
from pathlib import Path

import cv2
import numpy as np

from acquisition_augmentation_v2 import (
    EXPERIMENTS,
    CONFIG as AUGMENTATION_CONFIG,
    prepare_augmented_input
)
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import tensorflow as tf

from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_auc_score
)

from preprocessing import (
    CLASSES,
    PIPELINES,
    IMAGE_SIZE,
    load_image
)


# ==================================================
# 1. CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parent

DATASET = ROOT / "reconstructed_dataset"

OUTPUT = ROOT / "results" / "corrective_cnn"

SEED = 42
BATCH_SIZE = 16

HEAD_EPOCHS = 15
FINETUNE_EPOCHS = 20

HEAD_LR = 0.001
FINETUNE_LR = 0.00001

UNFREEZE_LAYERS = 30
DROPOUT = 0.3

NUM_CLASSES = len(CLASSES)

EXTENSIONS = {
    ".jpg", ".jpeg", ".png",
    ".bmp", ".tif", ".tiff", ".webp"
}

EXPECTED_COUNTS = {
    "Training": 4552,
    "Validation": 977
}


# ==================================================
# 2. COMMAND-LINE ARGUMENTS
# ==================================================

parser = argparse.ArgumentParser()

parser.add_argument(
    "--experiment",
    choices=EXPERIMENTS + ["all"],
    default="all"
)

parser.add_argument(
    "--smoke-test",
    action="store_true"
)

args = parser.parse_args()

if args.smoke_test:
    OUTPUT = OUTPUT / "smoke_test"

OUTPUT.mkdir(parents=True, exist_ok=True)


# ==================================================
# 3. GPU CONFIGURATION
# ==================================================

gpus = tf.config.list_physical_devices("GPU")

if not gpus:
    raise RuntimeError("GPU not detected")

for gpu in gpus:
    tf.config.experimental.set_memory_growth(
        gpu, True
    )

tf.keras.utils.set_random_seed(SEED)

try:
    tf.config.experimental.enable_op_determinism()
except Exception as exc:
    print("Determinism warning:", exc)

print("=" * 60)
print("BRAINVITA - Corrective CNN Training")
print("=" * 60)

print("GPU:", gpus)
print("TensorFlow:", tf.__version__)
print("Batch size:", BATCH_SIZE)


# ==================================================
# 4. COLLECT DATASET FILES
# ==================================================

def collect_files(split):

    if split not in EXPECTED_COUNTS:
        raise ValueError("Unauthorized split")

    paths = []
    labels = []

    for index, label in enumerate(CLASSES):

        folder = DATASET / split / label

        files = sorted([
            p for p in folder.rglob("*")
            if p.is_file()
            and p.suffix.lower() in EXTENSIONS
        ])

        print(
            f"{split}/{label}: {len(files)}"
        )

        paths.extend(str(p) for p in files)

        labels.extend(
            [index] * len(files)
        )

    assert len(paths) == EXPECTED_COUNTS[split]

    return (
        np.asarray(paths),
        np.asarray(labels, dtype=np.int32)
    )


train_paths, train_labels = collect_files(
    "Training"
)

val_paths, val_labels = collect_files(
    "Validation"
)


# ==================================================
# 5. CLASS WEIGHTS
# ==================================================

weights = compute_class_weight(
    class_weight="balanced",
    classes=np.arange(NUM_CLASSES),
    y=train_labels
)

class_weights = {
    int(i): float(weight)
    for i, weight in enumerate(weights)
}

print("\nClass weights:")

for index, label in enumerate(CLASSES):

    print(
        label,
        round(class_weights[index], 4)
    )


# ==================================================
# 6. TENSORFLOW DATA PIPELINE
# ==================================================

def make_dataset(
    paths,
    labels,
    pipeline,
    training=False
):

    if pipeline not in EXPERIMENTS:
        raise ValueError(
            f"Unknown experiment: {pipeline}"
        )

    def read_training_image(
        sample,
        random_seed
    ):

        path, label, image_index = sample

        def numpy_loader(
            raw_path,
            raw_index,
            raw_seed
        ):

            decoded = raw_path.decode("utf-8")

            image = cv2.imread(
                decoded,
                cv2.IMREAD_GRAYSCALE
            )

            if image is None:
                raise ValueError(
                    f"Unreadable image: {decoded}"
                )

            seed = np.random.SeedSequence([
                SEED,
                int(raw_index),
                int(raw_seed)
            ])

            seed = int(
                seed.generate_state(
                    1,
                    dtype=np.uint64
                )[0]
            )

            return prepare_augmented_input(
                image,
                experiment=pipeline,
                seed=seed,
                training=True
            )

        image = tf.numpy_function(
            numpy_loader,
            [
                path,
                image_index,
                random_seed
            ],
            tf.float32
        )

        image.set_shape(
            (IMAGE_SIZE, IMAGE_SIZE, 3)
        )

        label.set_shape(())

        return image, label

    def read_validation_image(path, label):

        def numpy_loader(raw_path):

            return load_image(
                raw_path.decode("utf-8"),
                "P2_Normalization"
            )

        image = tf.numpy_function(
            numpy_loader,
            [path],
            tf.float32
        )

        image.set_shape(
            (IMAGE_SIZE, IMAGE_SIZE, 3)
        )

        label.set_shape(())

        return image, label

    if training:

        indices = np.arange(
            len(paths),
            dtype=np.int64
        )

        dataset = tf.data.Dataset.from_tensor_slices(
            (paths, labels, indices)
        )

        dataset = dataset.shuffle(
            len(paths),
            seed=SEED,
            reshuffle_each_iteration=True
        )

        random_seeds = tf.data.Dataset.random(
            seed=SEED + 1000,
            rerandomize_each_iteration=True
        )

        dataset = tf.data.Dataset.zip(
            (dataset, random_seeds)
        )

        dataset = dataset.map(
            read_training_image,
            num_parallel_calls=4,
            deterministic=True
        )

    else:

        dataset = tf.data.Dataset.from_tensor_slices(
            (paths, labels)
        )

        dataset = dataset.map(
            read_validation_image,
            num_parallel_calls=4,
            deterministic=True
        )

    dataset = dataset.batch(BATCH_SIZE)

    dataset = dataset.prefetch(2)

    return dataset


# ==================================================
# 7. BALANCED ACCURACY METRIC
# ==================================================

@tf.keras.utils.register_keras_serializable(
    package="Brainvita"
)
class BalancedAccuracy(tf.keras.metrics.Metric):

    def __init__(
        self,
        num_classes=4,
        name="balanced_accuracy",
        **kwargs
    ):

        super().__init__(
            name=name,
            **kwargs
        )

        self.num_classes = num_classes

        self.cm = self.add_weight(
            name="confusion_matrix",
            shape=(num_classes, num_classes),
            initializer="zeros"
        )

    def update_state(
        self,
        y_true,
        y_pred,
        sample_weight=None
    ):

        y_true = tf.cast(
            tf.reshape(y_true, [-1]),
            tf.int32
        )

        y_pred = tf.argmax(
            y_pred,
            axis=-1,
            output_type=tf.int32
        )

        matrix = tf.math.confusion_matrix(
            y_true,
            y_pred,
            num_classes=self.num_classes,
            dtype=self.dtype
        )

        self.cm.assign_add(matrix)

    def result(self):

        recall = tf.math.divide_no_nan(
            tf.linalg.diag_part(self.cm),
            tf.reduce_sum(self.cm, axis=1)
        )

        return tf.reduce_mean(recall)

    def reset_state(self):

        self.cm.assign(
            tf.zeros_like(self.cm)
        )

    def get_config(self):

        config = super().get_config()

        config.update({
            "num_classes": self.num_classes
        })

        return config


# ==================================================
# 8. BUILD MODEL
# ==================================================

def build_model():

    backbone = tf.keras.applications.EfficientNetB0(
        include_top=False,
        weights="imagenet",
        input_shape=(
            IMAGE_SIZE,
            IMAGE_SIZE,
            3
        )
    )

    backbone.trainable = False

    inputs = tf.keras.Input(
        shape=(IMAGE_SIZE, IMAGE_SIZE, 3)
    )

    x = backbone(
        inputs,
        training=False
    )

    x = tf.keras.layers.GlobalAveragePooling2D()(x)

    x = tf.keras.layers.Dropout(
        DROPOUT,
        seed=SEED
    )(x)

    outputs = tf.keras.layers.Dense(
        NUM_CLASSES,
        activation="softmax",
        dtype="float32"
    )(x)

    model = tf.keras.Model(
        inputs,
        outputs
    )

    return model, backbone


def compile_model(model, learning_rate):

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=learning_rate
        ),
        loss="sparse_categorical_crossentropy",
        metrics=[
            "accuracy",
            BalancedAccuracy(NUM_CLASSES)
        ],
        jit_compile=False
    )


# ==================================================
# 9. TRAINING CALLBACKS
# ==================================================

def make_callbacks(folder, stage):

    return [

        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(
                folder / f"{stage}_best.weights.h5"
            ),
            monitor="val_balanced_accuracy",
            mode="max",
            save_best_only=True,
            save_weights_only=True,
            verbose=1
        ),

        tf.keras.callbacks.EarlyStopping(
            monitor="val_balanced_accuracy",
            mode="max",
            patience=5,
            restore_best_weights=True,
            verbose=1
        ),

        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-7,
            verbose=1
        ),

        tf.keras.callbacks.CSVLogger(
            str(folder / f"{stage}_history.csv")
        ),

        tf.keras.callbacks.TerminateOnNaN()
    ]


# ==================================================
# 10. EVALUATION FUNCTIONS
# ==================================================

def evaluate_predictions(probabilities):

    predicted = np.argmax(
        probabilities,
        axis=1
    )

    no_tumor_index = CLASSES.index("notumor")

    binary_true = (
        val_labels != no_tumor_index
    ).astype(int)

    tumor_probability = (
        1 - probabilities[:, no_tumor_index]
    )

    binary_pred = (
        tumor_probability >= 0.5
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        binary_true,
        binary_pred,
        labels=[0, 1]
    ).ravel()

    return {
        "multiclass_accuracy":
            float(accuracy_score(
                val_labels, predicted
            )),

        "multiclass_balanced_accuracy":
            float(balanced_accuracy_score(
                val_labels, predicted
            )),

        "multiclass_macro_f1":
            float(f1_score(
                val_labels,
                predicted,
                average="macro"
            )),

        "binary_accuracy":
            float(accuracy_score(
                binary_true, binary_pred
            )),

        "binary_balanced_accuracy":
            float(balanced_accuracy_score(
                binary_true, binary_pred
            )),

        "binary_macro_f1":
            float(f1_score(
                binary_true,
                binary_pred,
                average="macro"
            )),

        "binary_roc_auc":
            float(roc_auc_score(
                binary_true,
                tumor_probability
            )),

        "sensitivity":
            float(tp / (tp + fn)),

        "specificity":
            float(tn / (tn + fp)),

        "false_negatives": int(fn),
        "false_positives": int(fp)
    }


# ==================================================
# 11. SAVE EVALUATION REPORTS
# ==================================================

def save_reports(
    probabilities,
    folder,
    pipeline
):

    predicted = np.argmax(
        probabilities,
        axis=1
    )

    no_tumor_index = CLASSES.index("notumor")

    binary_true = (
        val_labels != no_tumor_index
    ).astype(int)

    tumor_probability = (
        1 - probabilities[:, no_tumor_index]
    )

    binary_pred = (
        tumor_probability >= 0.5
    ).astype(int)

    report = classification_report(
        val_labels,
        predicted,
        labels=list(range(NUM_CLASSES)),
        target_names=CLASSES,
        output_dict=True,
        zero_division=0
    )

    pd.DataFrame(report).T.to_csv(
        folder / "multiclass_report.csv"
    )

    binary_report = classification_report(
        binary_true,
        binary_pred,
        labels=[0, 1],
        target_names=["notumor", "tumor"],
        output_dict=True,
        zero_division=0
    )

    pd.DataFrame(binary_report).T.to_csv(
        folder / "binary_report.csv"
    )

    predictions = pd.DataFrame({
        "path": [
            str(Path(p).relative_to(DATASET))
            for p in val_paths
        ],
        "true_class": [
            CLASSES[i] for i in val_labels
        ],
        "predicted_class": [
            CLASSES[i] for i in predicted
        ],
        "tumor_probability": tumor_probability,
        "binary_true": binary_true,
        "binary_prediction": binary_pred
    })

    for index, label in enumerate(CLASSES):

        predictions[f"prob_{label}"] = (
            probabilities[:, index]
        )

    predictions.to_csv(
        folder / "validation_predictions.csv",
        index=False
    )

    for name, actual, pred, names in [

        (
            "multiclass",
            val_labels,
            predicted,
            CLASSES
        ),

        (
            "binary",
            binary_true,
            binary_pred,
            ["notumor", "tumor"]
        )
    ]:

        matrix = confusion_matrix(
            actual,
            pred,
            labels=list(range(len(names)))
        )

        fig, ax = plt.subplots(
            figsize=(7, 6)
        )

        display = ConfusionMatrixDisplay(
            matrix,
            display_labels=names
        )

        display.plot(
            ax=ax,
            cmap="Blues",
            colorbar=False
        )

        ax.set_title(
            f"{pipeline} - {name}"
        )

        plt.tight_layout()

        plt.savefig(
            folder / f"{name}_confusion_matrix.png",
            dpi=200
        )

        plt.close()


# ==================================================
# 12. PLOT TRAINING HISTORY
# ==================================================

def plot_history(
    head_history,
    finetune_history,
    folder
):

    head = pd.DataFrame(head_history.history)

    fine = pd.DataFrame(
        finetune_history.history
    )

    history = pd.concat(
        [head, fine],
        ignore_index=True
    )

    history.to_csv(
        folder / "complete_history.csv",
        index=False
    )

    epochs = np.arange(
        1, len(history) + 1
    )

    for metric in [
        "loss",
        "accuracy",
        "balanced_accuracy"
    ]:

        fig, ax = plt.subplots(
            figsize=(10, 6)
        )

        ax.plot(
            epochs,
            history[metric],
            label="Training"
        )

        ax.plot(
            epochs,
            history[f"val_{metric}"],
            label="Validation"
        )

        ax.axvline(
            len(head) + 0.5,
            linestyle="--",
            color="red",
            label="Fine-tuning begins"
        )

        ax.set_xlabel("Epoch")
        ax.set_ylabel(metric)
        ax.legend()
        ax.grid(alpha=0.3)

        plt.tight_layout()

        plt.savefig(
            folder / f"{metric}_curve.png",
            dpi=200
        )

        plt.close()


# ==================================================
# 13. RUN ONE CONTROLLED EXPERIMENT
# ==================================================

def run_experiment(pipeline):

    tf.keras.backend.clear_session()
    gc.collect()

    tf.keras.utils.set_random_seed(SEED)

    folder = OUTPUT / pipeline

    # Prevent accidental overwriting.
    folder.mkdir(
        parents=True,
        exist_ok=False
    )

    start = time.perf_counter()

    print("\n" + "=" * 60)
    print("EXPERIMENT:", pipeline)
    print("=" * 60)

    train_dataset = make_dataset(
        train_paths,
        train_labels,
        pipeline,
        training=True
    )

    val_dataset = make_dataset(
        val_paths,
        val_labels,
        pipeline
    )

    model, backbone = build_model()

    config = {
        "pipeline": pipeline,
        "classes": CLASSES,
        "seed": SEED,
        "batch_size": BATCH_SIZE,
        "image_size": IMAGE_SIZE,
        "head_epochs": HEAD_EPOCHS,
        "finetune_epochs": FINETUNE_EPOCHS,
        "head_lr": HEAD_LR,
        "finetune_lr": FINETUNE_LR,
        "unfreeze_layers": UNFREEZE_LAYERS,
        "dropout": DROPOUT,
        "class_weights": class_weights,
        "smoke_test": args.smoke_test,
        "experiment": pipeline,
        "preprocessing": "P2_Normalization",
        "augmentation_version": "V2",
        "augmentation_config": AUGMENTATION_CONFIG,
        "augmentation_seed": SEED + 1000,
        "epoch_varying_augmentation": True
    }

    with open(
        folder / "configuration.json",
        "w"
    ) as file:

        json.dump(config, file, indent=4)

    # ----------------------------------------------
    # Stage 1: Frozen backbone
    # ----------------------------------------------

    print("\nSTAGE 1 - Frozen backbone")

    compile_model(
        model,
        HEAD_LR
    )

    if args.smoke_test:

        print("\nRunning smoke test...")

        model.fit(
            train_dataset.take(2),
            validation_data=val_dataset.take(2),
            epochs=1,
            class_weight=class_weights
        )

        # Check fine-tuning as well.
        backbone.trainable = True

        for layer in backbone.layers[:-UNFREEZE_LAYERS]:
            layer.trainable = False

        for layer in backbone.layers:

            if isinstance(
                layer,
                tf.keras.layers.BatchNormalization
            ):
                layer.trainable = False

        compile_model(
            model,
            FINETUNE_LR
        )

        model.fit(
            train_dataset.take(2),
            validation_data=val_dataset.take(2),
            epochs=1,
            class_weight=class_weights
        )

        print("\nSMOKE TEST PASSED")
        return None

    head_history = model.fit(
        train_dataset,
        validation_data=val_dataset,
        epochs=HEAD_EPOCHS,
        class_weight=class_weights,
        callbacks=make_callbacks(
            folder,
            "head"
        )
    )

    model.load_weights(
        folder / "head_best.weights.h5"
    )

    head_probabilities = model.predict(
        val_dataset,
        verbose=1
    )

    head_metrics = evaluate_predictions(
        head_probabilities
    )

    # ----------------------------------------------
    # Stage 2: Partial fine-tuning
    # ----------------------------------------------

    print("\nSTAGE 2 - Partial fine-tuning")

    backbone.trainable = True

    for layer in backbone.layers[:-UNFREEZE_LAYERS]:
        layer.trainable = False

    for layer in backbone.layers:

        if isinstance(
            layer,
            tf.keras.layers.BatchNormalization
        ):
            layer.trainable = False

    compile_model(
        model,
        FINETUNE_LR
    )

    fine_history = model.fit(
        train_dataset,
        validation_data=val_dataset,
        epochs=FINETUNE_EPOCHS,
        class_weight=class_weights,
        callbacks=make_callbacks(
            folder,
            "finetune"
        )
    )

    model.load_weights(
        folder / "finetune_best.weights.h5"
    )

    fine_probabilities = model.predict(
        val_dataset,
        verbose=1
    )

    fine_metrics = evaluate_predictions(
        fine_probabilities
    )

    # ----------------------------------------------
    # Select best stage using validation BA
    # ----------------------------------------------

    metric = "multiclass_balanced_accuracy"

    if head_metrics[metric] >= fine_metrics[metric]:

        selected_stage = "head"

        model.load_weights(
            folder / "head_best.weights.h5"
        )

        backbone.trainable = False

        compile_model(
            model,
            HEAD_LR
        )

        probabilities = head_probabilities

    else:

        selected_stage = "finetune"

        probabilities = fine_probabilities

    model.save(
        folder / "best_model.keras"
    )

    metrics = evaluate_predictions(
        probabilities
    )

    metrics.update({
        "pipeline": pipeline,
        "selected_stage": selected_stage,
        "head_epochs_completed":
            len(head_history.history["loss"]),
        "finetune_epochs_completed":
            len(fine_history.history["loss"]),
        "training_minutes":
            (time.perf_counter() - start) / 60
    })

    stage_results = {
        "head": head_metrics,
        "finetune": fine_metrics,
        "selected_stage": selected_stage
    }

    with open(
        folder / "stage_comparison.json",
        "w"
    ) as file:

        json.dump(
            stage_results,
            file,
            indent=4
        )

    with open(
        folder / "metrics.json",
        "w"
    ) as file:

        json.dump(
            metrics,
            file,
            indent=4
        )

    save_reports(
        probabilities,
        folder,
        pipeline
    )

    plot_history(
        head_history,
        fine_history,
        folder
    )

    print("\nFINAL EXPERIMENT RESULTS")

    for key, value in metrics.items():

        print(f"{key}: {value}")

    del model
    del backbone
    del train_dataset
    del val_dataset

    tf.keras.backend.clear_session()
    gc.collect()

    return metrics


# ==================================================
# 14. EXECUTE EXPERIMENTS
# ==================================================

selected_pipelines = (
    EXPERIMENTS
    if args.experiment == "all"
    else [args.experiment]
)

for pipeline in selected_pipelines:

    run_experiment(pipeline)


# ==================================================
# 15. COMBINED COMPARISON
# ==================================================

if not args.smoke_test:

    results = []

    for pipeline in EXPERIMENTS:

        metrics_path = (
            OUTPUT / pipeline / "metrics.json"
        )

        if metrics_path.exists():

            with open(metrics_path) as file:

                results.append(json.load(file))

    if results:

        df = pd.DataFrame(results)

        df.to_csv(
            OUTPUT / "cnn_comparison.csv",
            index=False
        )

        print("\n" + "=" * 60)
        print("CORRECTIVE CNN COMPARISON")
        print("=" * 60)

        print(
            df.round(4).to_string(index=False)
        )

        comparison = df.set_index(
            "pipeline"
        )[[
            "binary_balanced_accuracy",
            "multiclass_balanced_accuracy"
        ]] * 100

        ax = comparison.plot(
            kind="bar",
            figsize=(10, 6)
        )

        for container in ax.containers:

            ax.bar_label(
                container,
                fmt="%.2f%%",
                padding=3
            )

        ax.set_ylim(0, 110)

        ax.set_ylabel(
            "Balanced Accuracy (%)"
        )

        ax.set_title(
            "BRAINVITA - Corrective CNN Comparison"
        )

        plt.xticks(rotation=15)
        plt.tight_layout()

        plt.savefig(
            OUTPUT / "cnn_comparison.png",
            dpi=200
        )

        plt.close()


print("\n" + "=" * 60)
print("CORRECTIVE CNN EXECUTION COMPLETED")
print("=" * 60)

print("Results:", OUTPUT)
print("Testing partition was not accessed.")
print("Original dataset images were not modified.")
print("Previous models were not overwritten.")

