
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)


# ==================================================
# 1. CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parent

FEATURE_FILE = (
    ROOT / "results"
    / "shortcut_learning_audit"
    / "statistical_features.csv"
)

OUTPUT = (
    ROOT / "results"
    / "statistical_feature_ablation"
)

OUTPUT.mkdir(parents=True, exist_ok=True)

SEED = 42

print("=" * 60)
print("BRAINVITA - Statistical Feature Ablation")
print("=" * 60)


# ==================================================
# 2. LOAD EXISTING FEATURES
# ==================================================

df = pd.read_csv(FEATURE_FILE)

train = df[df["split"] == "Training"].copy()
val = df[df["split"] == "Validation"].copy()

ALL_FEATURES = [
    col for col in df.columns
    if col not in [
        "path",
        "split",
        "class",
        "binary_class"
    ]
]

RESOLUTION = [
    "width",
    "height",
    "aspect_ratio"
]

SHARPNESS = ["sharpness"]

INTENSITY = [
    "mean_intensity",
    "contrast",
    "bright_ratio",
    "dark_ratio",
    "background_ratio",
    "percentile_10",
    "percentile_25",
    "percentile_50",
    "percentile_75",
    "percentile_90",
    "intensity_range"
]

TEXTURE = [
    "sharpness",
    "entropy"
]

print("\nTraining samples:", len(train))
print("Validation samples:", len(val))
print("Total features:", len(ALL_FEATURES))


# ==================================================
# 3. DEFINE ABLATION EXPERIMENTS
# ==================================================

EXPERIMENTS = {

    "E1_All_Features": ALL_FEATURES,

    "E2_Sharpness_Only": SHARPNESS,

    "E3_Resolution_Only": RESOLUTION,

    "E4_Sharpness_Resolution":
        SHARPNESS + RESOLUTION,

    "E5_Without_Sharpness": [
        f for f in ALL_FEATURES
        if f not in SHARPNESS
    ],

    "E6_Without_Resolution": [
        f for f in ALL_FEATURES
        if f not in RESOLUTION
    ],

    "E7_Without_Both": [
        f for f in ALL_FEATURES
        if f not in SHARPNESS + RESOLUTION
    ],

    "E8_Intensity_Only": INTENSITY,

    "E9_Texture_Only": TEXTURE
}

TASKS = {
    "binary": "binary_class",
    "multiclass": "class"
}

results = []


# ==================================================
# 4. RUN RANDOM FOREST EXPERIMENTS
# ==================================================

for task, target in TASKS.items():

    print("\n" + "=" * 60)
    print(task.upper(), "ABLATION STUDY")
    print("=" * 60)

    y_train = train[target]
    y_val = val[target]

    for name, features in EXPERIMENTS.items():

        print("\nExperiment:", name)
        print("Features:", len(features))

        X_train = train[features]
        X_val = val[features]

        model = RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            min_samples_leaf=3,
            class_weight="balanced",
            random_state=SEED,
            n_jobs=-1
        )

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
            "experiment": name,
            "feature_count": len(features),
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

        (OUTPUT / f"{task}_{name}.txt").write_text(
            report
        )


# ==================================================
# 5. SINGLE SHARPNESS THRESHOLD
# ==================================================

print("\n" + "=" * 60)
print("SINGLE SHARPNESS THRESHOLD EXPERIMENT")
print("=" * 60)

stump = DecisionTreeClassifier(
    max_depth=1,
    class_weight="balanced",
    random_state=SEED
)

stump.fit(
    train[["sharpness"]],
    train["binary_class"]
)

predictions = stump.predict(
    val[["sharpness"]]
)

threshold = stump.tree_.threshold[0]

print(f"\nLearned threshold: {threshold:.4f}")

if stump.tree_.node_count > 1:

    left = stump.tree_.children_left[0]
    right = stump.tree_.children_right[0]

    left_class = stump.classes_[
        np.argmax(stump.tree_.value[left])
    ]

    right_class = stump.classes_[
        np.argmax(stump.tree_.value[right])
    ]

    print(
        f"Sharpness <= {threshold:.4f}: "
        f"{left_class}"
    )

    print(
        f"Sharpness > {threshold:.4f}: "
        f"{right_class}"
    )

stump_accuracy = accuracy_score(
    val["binary_class"],
    predictions
)

stump_balanced = balanced_accuracy_score(
    val["binary_class"],
    predictions
)

stump_f1 = f1_score(
    val["binary_class"],
    predictions,
    average="macro"
)

print(f"\nAccuracy: {stump_accuracy:.4f}")
print(f"Balanced accuracy: {stump_balanced:.4f}")
print(f"Macro F1: {stump_f1:.4f}")

report = classification_report(
    val["binary_class"],
    predictions,
    zero_division=0
)

print("\nClassification report:")
print(report)

matrix = confusion_matrix(
    val["binary_class"],
    predictions,
    labels=["notumor", "tumor"]
)

print("Confusion matrix:")
print(matrix)

(OUTPUT / "sharpness_threshold_report.txt").write_text(
    f"Threshold: {threshold:.4f}\n"
    f"Accuracy: {stump_accuracy:.4f}\n"
    f"Balanced accuracy: {stump_balanced:.4f}\n"
    f"Macro F1: {stump_f1:.4f}\n\n"
    + report
    + "\nConfusion matrix:\n"
    + str(matrix)
)

results.append({
    "task": "binary",
    "experiment": "E10_Sharpness_Threshold",
    "feature_count": 1,
    "accuracy": stump_accuracy,
    "balanced_accuracy": stump_balanced,
    "macro_f1": stump_f1
})


# ==================================================
# 6. SHARPNESS DISTRIBUTION AND THRESHOLD
# ==================================================

plt.figure(figsize=(11, 6))

for label in ["tumor", "notumor"]:

    values = val.loc[
        val["binary_class"] == label,
        "sharpness"
    ]

    plt.hist(
        np.log10(values + 1),
        bins=35,
        density=True,
        alpha=0.5,
        label=label
    )

if threshold >= 0:

    plt.axvline(
        np.log10(threshold + 1),
        color="red",
        linestyle="--",
        linewidth=2,
        label=f"Threshold: {threshold:.2f}"
    )

plt.xlabel("log10(Sharpness + 1)")
plt.ylabel("Density")

plt.title(
    "BRAINVITA - Single Sharpness Threshold"
)

plt.legend()
plt.tight_layout()

plt.savefig(
    OUTPUT / "sharpness_threshold.png",
    dpi=200
)

plt.close()


# ==================================================
# 7. SAVE EXPERIMENT RESULTS
# ==================================================

results_df = pd.DataFrame(results)

results_df.to_csv(
    OUTPUT / "ablation_results.csv",
    index=False
)

print("\n" + "=" * 60)
print("FINAL ABLATION RESULTS")
print("=" * 60)

print(
    results_df.round(4).to_string(index=False)
)


# ==================================================
# 8. PERFORMANCE DECREASE FROM BASELINE
# ==================================================

comparison = results_df.copy()

for task in TASKS:

    baseline = comparison.loc[
        (comparison["task"] == task)
        & (
            comparison["experiment"]
            == "E1_All_Features"
        ),
        "balanced_accuracy"
    ].iloc[0]

    mask = comparison["task"] == task

    comparison.loc[
        mask,
        "drop_from_baseline_pp"
    ] = (
        baseline
        - comparison.loc[
            mask,
            "balanced_accuracy"
        ]
    ) * 100

comparison.to_csv(
    OUTPUT / "ablation_performance_drop.csv",
    index=False
)

print("\nPERFORMANCE DROP FROM FULL BASELINE")

print(
    comparison[
        [
            "task",
            "experiment",
            "balanced_accuracy",
            "drop_from_baseline_pp"
        ]
    ].round(4).to_string(index=False)
)


# ==================================================
# 9. GENERATE COMPARISON GRAPHS
# ==================================================

for task in TASKS:

    subset = results_df[
        results_df["task"] == task
    ].copy()

    subset = subset.sort_values(
        "balanced_accuracy"
    )

    scores = (
        subset["balanced_accuracy"] * 100
    )

    plt.figure(figsize=(12, 7))

    bars = plt.barh(
        subset["experiment"],
        scores,
        color="steelblue"
    )

    plt.bar_label(
        bars,
        fmt="%.2f%%",
        padding=4
    )

    chance = 50 if task == "binary" else 25

    plt.axvline(
        chance,
        color="red",
        linestyle="--",
        label=f"Chance baseline: {chance}%"
    )

    plt.xlim(0, 110)

    plt.xlabel("Balanced Accuracy (%)")

    plt.title(
        f"BRAINVITA - {task.title()} Feature Ablation"
    )

    plt.legend(loc="lower right")
    plt.tight_layout()

    plt.savefig(
        OUTPUT / f"{task}_ablation.png",
        dpi=200
    )

    plt.close()


# ==================================================
# 10. FINAL SUMMARY
# ==================================================

print("\n" + "=" * 60)
print("STATISTICAL FEATURE ABLATION COMPLETED")
print("=" * 60)

print("\nTotal experiments:", len(results_df))

print("\nReports saved to:")
print(OUTPUT)

print("\nTesting partition was not accessed.")
print("No dataset images were modified.")
print("No existing model files were modified.")
print("No new trained models were saved.")
