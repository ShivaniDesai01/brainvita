
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score
)

from sklearn.inspection import permutation_importance


# ==================================================
# 1. CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parent

DATASET = ROOT / "reconstructed_dataset"
REPORTS = ROOT / "results" / "shortcut_learning_audit"

REPORTS.mkdir(parents=True, exist_ok=True)

SPLITS = ["Training", "Validation"]

CLASSES = [
    "glioma",
    "meningioma",
    "notumor",
    "pituitary"
]

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

SEED = 42

print("=" * 60)
print("BRAINVITA - Shortcut Learning Audit")
print("=" * 60)


# ==================================================
# 2. STATISTICAL FEATURE EXTRACTION
# ==================================================

def extract_features(path):

    img = cv2.imread(
        str(path),
        cv2.IMREAD_GRAYSCALE
    )

    if img is None:
        raise ValueError(f"Unreadable image: {path}")

    height, width = img.shape

    histogram = np.bincount(
        img.ravel(),
        minlength=256
    ).astype(float)

    probabilities = histogram / histogram.sum()
    probabilities = probabilities[probabilities > 0]

    entropy = -np.sum(
        probabilities * np.log2(probabilities)
    )

    return {
        "width": width,
        "height": height,
        "aspect_ratio": width / height,

        "mean_intensity": np.mean(img),
        "contrast": np.std(img),

        "sharpness": cv2.Laplacian(
            img, cv2.CV_64F
        ).var(),

        "bright_ratio": np.mean(img > 220),
        "dark_ratio": np.mean(img < 30),
        "background_ratio": np.mean(img < 10),

        "entropy": entropy,

        "percentile_10": np.percentile(img, 10),
        "percentile_25": np.percentile(img, 25),
        "percentile_50": np.percentile(img, 50),
        "percentile_75": np.percentile(img, 75),
        "percentile_90": np.percentile(img, 90),

        "intensity_range": (
            float(img.max()) - float(img.min())
        )
    }


# ==================================================
# 3. BUILD FEATURE DATASET
# ==================================================

records = []

for split in SPLITS:

    for label in CLASSES:

        folder = DATASET / split / label

        files = sorted(
            p for p in folder.iterdir()
            if p.suffix.lower() in EXTENSIONS
        )

        print(f"\nProcessing {split}/{label}")
        print("Images:", len(files))

        for path in files:

            features = extract_features(path)

            features.update({
                "path": str(path.relative_to(ROOT)),
                "split": split,
                "class": label,
                "binary_class": (
                    "notumor"
                    if label == "notumor"
                    else "tumor"
                )
            })

            records.append(features)


df = pd.DataFrame(records)

df.to_csv(
    REPORTS / "statistical_features.csv",
    index=False
)

FEATURES = [
    col for col in df.columns
    if col not in [
        "path",
        "split",
        "class",
        "binary_class"
    ]
]

print("\nTotal images:", len(df))
print("Numerical features:", len(FEATURES))


# ==================================================
# 4. CLASS-WISE FEATURE STATISTICS
# ==================================================

statistics = df.groupby(
    ["split", "class"]
)[FEATURES].mean()

statistics.to_csv(
    REPORTS / "class_feature_statistics.csv"
)

print("\nCLASS-WISE STATISTICS")
print("=" * 60)
print(statistics.round(4).to_string())


# ==================================================
# 5. TRAINING AND VALIDATION PARTITIONS
# ==================================================

train = df[df["split"] == "Training"]
val = df[df["split"] == "Validation"]

X_train = train[FEATURES]
X_val = val[FEATURES]

print("\nTraining samples:", len(train))
print("Validation samples:", len(val))


# ==================================================
# 6. MODEL CONFIGURATION
# ==================================================

def create_models():

    return {
        "Majority_Baseline": DummyClassifier(
            strategy="most_frequent"
        ),

        "Logistic_Regression": make_pipeline(
            StandardScaler(),

            LogisticRegression(
                max_iter=2000,
                class_weight="balanced",
                random_state=SEED
            )
        ),

        "Random_Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            min_samples_leaf=3,
            class_weight="balanced",
            random_state=SEED,
            n_jobs=-1
        )
    }


results = []


# ==================================================
# 7. CLASSIFICATION EXPERIMENTS
# ==================================================

tasks = {
    "binary": "binary_class",
    "multiclass": "class"
}

for task, target in tasks.items():

    print("\n" + "=" * 60)
    print(task.upper(), "CLASSIFICATION")
    print("=" * 60)

    y_train = train[target]
    y_val = val[target]

    models = create_models()

    for name, model in models.items():

        print("\nTraining:", name)

        model.fit(X_train, y_train)

        predictions = model.predict(X_val)

        accuracy = accuracy_score(
            y_val, predictions
        )

        balanced = balanced_accuracy_score(
            y_val, predictions
        )

        macro_f1 = f1_score(
            y_val,
            predictions,
            average="macro"
        )

        results.append({
            "task": task,
            "model": name,
            "accuracy": accuracy,
            "balanced_accuracy": balanced,
            "macro_f1": macro_f1
        })

        print(f"Accuracy: {accuracy:.4f}")
        print(f"Balanced accuracy: {balanced:.4f}")
        print(f"Macro F1: {macro_f1:.4f}")

        report = classification_report(
            y_val,
            predictions,
            zero_division=0
        )

        print(report)

        (REPORTS / f"{task}_{name}_report.txt").write_text(
            report
        )

        labels = sorted(y_val.unique())

        matrix = confusion_matrix(
            y_val,
            predictions,
            labels=labels
        )

        display = ConfusionMatrixDisplay(
            confusion_matrix=matrix,
            display_labels=labels
        )

        display.plot(
            cmap="Blues",
            values_format="d"
        )

        plt.title(f"{task} - {name}")
        plt.tight_layout()

        plt.savefig(
            REPORTS / f"{task}_{name}_confusion.png",
            dpi=200
        )

        plt.close()

        # ==========================================
        # 8. RANDOM FOREST FEATURE IMPORTANCE
        # ==========================================

        if name == "Random_Forest":

            importance = permutation_importance(
                model,
                X_val,
                y_val,
                scoring="balanced_accuracy",
                n_repeats=10,
                random_state=SEED,
                n_jobs=2
            )

            importance_df = pd.DataFrame({
                "feature": FEATURES,
                "importance": importance.importances_mean,
                "std": importance.importances_std
            }).sort_values(
                "importance",
                ascending=False
            )

            importance_df.to_csv(
                REPORTS / f"{task}_feature_importance.csv",
                index=False
            )

            print("\nTOP STATISTICAL FEATURES")

            print(
                importance_df.head(10).round(4)
                .to_string(index=False)
            )

            plot_df = importance_df.sort_values(
                "importance"
            )

            plt.figure(figsize=(10, 7))

            plt.barh(
                plot_df["feature"],
                plot_df["importance"],
                xerr=plot_df["std"],
                color="steelblue"
            )

            plt.axvline(0, color="black", linewidth=0.8)

            plt.xlabel(
                "Decrease in balanced accuracy"
            )

            plt.title(
                f"BRAINVITA - {task} Feature Importance"
            )

            plt.tight_layout()

            plt.savefig(
                REPORTS / f"{task}_feature_importance.png",
                dpi=200
            )

            plt.close()


# ==================================================
# 9. MODEL COMPARISON
# ==================================================

results_df = pd.DataFrame(results)

results_df.to_csv(
    REPORTS / "model_comparison.csv",
    index=False
)

print("\n" + "=" * 60)
print("FINAL SHORTCUT LEARNING RESULTS")
print("=" * 60)

print(
    results_df.round(4).to_string(index=False)
)

comparison = results_df.pivot(
    index="model",
    columns="task",
    values="balanced_accuracy"
)

ax = comparison.plot(
    kind="bar",
    figsize=(10, 6),
    color=["steelblue", "darkorange"]
)

for container in ax.containers:

    ax.bar_label(
        container,
        fmt="%.3f",
        padding=3
    )

plt.title(
    "BRAINVITA - Statistical Feature Classification"
)

plt.ylabel("Balanced Accuracy")
plt.xlabel("")
plt.ylim(0, 1.12)
plt.xticks(rotation=15)
plt.tight_layout()

plt.savefig(
    REPORTS / "model_comparison.png",
    dpi=200
)

plt.close()


# ==================================================
# 10. FINAL SUMMARY
# ==================================================

print("\n" + "=" * 60)
print("SHORTCUT LEARNING AUDIT COMPLETED")
print("=" * 60)

print("\nReports saved to:")
print(REPORTS)

print("\nTesting partition was not accessed.")
print("No dataset images were modified.")
print("No existing model files were modified.")
print("No trained models were saved.")
