
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score
)

# ==================================================
# 1. CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parent

SOURCE = (
    ROOT / "results"
    / "controlled_preprocessing"
)

OUTPUT = (
    ROOT / "results"
    / "post_preprocessing_audit"
)

OUTPUT.mkdir(parents=True, exist_ok=True)

SEED = 42

PIPELINES = [
    "P0_Original",
    "P1_Resize",
    "P2_Normalization",
    "P3_CLAHE",
    "P4_Smoothing",
    "P5_Combined"
]

FEATURE_GROUPS = {

    "Resolution": [
        "width",
        "height",
        "aspect_ratio"
    ],

    "Sharpness": [
        "sharpness"
    ],

    "Intensity": [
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
    ],

    "Background": [
        "background_ratio",
        "dark_ratio"
    ],

    "Texture": [
        "sharpness",
        "entropy"
    ]
}

FEATURE_GROUPS["All_Features"] = list(
    dict.fromkeys(
        feature
        for group in FEATURE_GROUPS.values()
        for feature in group
    )
)

TASKS = {
    "binary": "binary_class",
    "multiclass": "class"
}

results = []

print("=" * 60)
print("BRAINVITA - Post-Preprocessing Shortcut Audit")
print("=" * 60)


# ==================================================
# 2. METRIC COLLECTION
# ==================================================

def record_result(
    pipeline,
    group,
    task,
    actual,
    predicted
):

    accuracy = accuracy_score(
        actual,
        predicted
    )

    balanced = balanced_accuracy_score(
        actual,
        predicted
    )

    macro_f1 = f1_score(
        actual,
        predicted,
        average="macro"
    )

    results.append({
        "pipeline": pipeline,
        "feature_group": group,
        "task": task,
        "accuracy": accuracy,
        "balanced_accuracy": balanced,
        "macro_f1": macro_f1
    })

    print(
        f"{group:22s} "
        f"{task:12s} "
        f"BA: {balanced * 100:.2f}% "
        f"F1: {macro_f1:.4f}"
    )


# ==================================================
# 3. FEATURE GROUP EXPERIMENTS
# ==================================================

for pipeline in PIPELINES:

    print("\n" + "=" * 60)
    print(pipeline)
    print("=" * 60)

    file = SOURCE / f"{pipeline}_features.csv"

    if not file.exists():
        raise FileNotFoundError(file)

    df = pd.read_csv(file)

    assert set(df["split"]) == {
        "Training",
        "Validation"
    }

    train = df[
        df["split"] == "Training"
    ]

    val = df[
        df["split"] == "Validation"
    ]

    assert len(train) == 4552
    assert len(val) == 977

    for group, features in FEATURE_GROUPS.items():

        for task, target in TASKS.items():

            model = RandomForestClassifier(
                n_estimators=200,
                max_depth=12,
                min_samples_leaf=3,
                class_weight="balanced",
                random_state=SEED,
                n_jobs=-1
            )

            model.fit(
                train[features],
                train[target]
            )

            predictions = model.predict(
                val[features]
            )

            record_result(
                pipeline,
                group,
                task,
                val[target],
                predictions
            )


    # ==============================================
    # 4. SINGLE SHARPNESS THRESHOLD
    # ==============================================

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

    record_result(
        pipeline,
        "Sharpness_Threshold",
        "binary",
        val["binary_class"],
        predictions
    )

    if stump.tree_.node_count > 1:

        threshold = stump.tree_.threshold[0]

        print(
            f"Learned sharpness threshold: "
            f"{threshold:.4f}"
        )

        probes = pd.DataFrame({
            "sharpness": [
                threshold - 1,
                threshold + 1
            ]
        })

        labels = stump.predict(probes)

        print(
            f"Below threshold: {labels[0]}"
        )

        print(
            f"Above threshold: {labels[1]}"
        )


# ==================================================
# 5. SAVE COMPLETE RESULTS
# ==================================================

results_df = pd.DataFrame(results)

results_df.to_csv(
    OUTPUT / "shortcut_audit_results.csv",
    index=False
)

print("\n" + "=" * 60)
print("FINAL SHORTCUT COMPARISON")
print("=" * 60)


# ==================================================
# 6. COMPARISON TABLES AND GRAPHS
# ==================================================

for task in TASKS:

    task_df = results_df[
        results_df["task"] == task
    ]

    comparison = task_df.pivot(
        index="feature_group",
        columns="pipeline",
        values="balanced_accuracy"
    )

    comparison = comparison.reindex(
        columns=PIPELINES
    )

    comparison = comparison * 100

    comparison.to_csv(
        OUTPUT / f"{task}_comparison.csv"
    )

    print(f"\n{task.upper()} (%)")

    print(
        comparison.round(2).to_string()
    )

    ax = comparison.plot(
        kind="bar",
        figsize=(16, 8),
        width=0.85
    )

    chance = (
        50 if task == "binary"
        else 25
    )

    ax.axhline(
        chance,
        color="red",
        linestyle="--",
        label=f"Chance: {chance}%"
    )

    ax.set_ylim(0, 105)

    ax.set_ylabel(
        "Balanced Accuracy (%)"
    )

    ax.set_title(
        f"BRAINVITA - {task.capitalize()} "
        "Post-Preprocessing Shortcut Audit"
    )

    plt.xticks(rotation=20)
    plt.legend(fontsize=8)
    plt.tight_layout()

    plt.savefig(
        OUTPUT / f"{task}_shortcut_comparison.png",
        dpi=200
    )

    plt.close()


# ==================================================
# 7. REDUCTION FROM ORIGINAL BASELINE
# ==================================================

baseline = results_df[
    results_df["pipeline"] == "P0_Original"
][[
    "feature_group",
    "task",
    "balanced_accuracy"
]].rename(columns={
    "balanced_accuracy": "original_balanced_accuracy"
})

reduction = results_df.merge(
    baseline,
    on=["feature_group", "task"],
    how="left"
)

reduction["reduction_pp"] = (
    reduction["original_balanced_accuracy"]
    - reduction["balanced_accuracy"]
) * 100

reduction.to_csv(
    OUTPUT / "shortcut_reduction.csv",
    index=False
)

print("\nP2 NORMALIZATION - REDUCTION FROM ORIGINAL")

p2 = reduction[
    reduction["pipeline"] == "P2_Normalization"
]

print(
    p2[[
        "feature_group",
        "task",
        "original_balanced_accuracy",
        "balanced_accuracy",
        "reduction_pp"
    ]].round(4).to_string(index=False)
)


# ==================================================
# 8. FINAL SUMMARY
# ==================================================

print("\n" + "=" * 60)
print("POST-PREPROCESSING AUDIT COMPLETED")
print("=" * 60)

print("\nTotal experiments:", len(results_df))

print("\nReports saved to:")
print(OUTPUT)

print("\nNo dataset images were accessed.")
print("Testing partition was not accessed.")
print("No dataset images were modified.")
print("No existing model files were modified.")
print("No new trained models were saved.")
