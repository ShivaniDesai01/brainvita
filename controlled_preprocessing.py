
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score
)

# ==================================================
# 1. CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parent

DATASET = ROOT / "reconstructed_dataset"

OUTPUT = (
    ROOT / "results"
    / "controlled_preprocessing"
)

OUTPUT.mkdir(parents=True, exist_ok=True)

PREVIEWS = OUTPUT / "previews"
PREVIEWS.mkdir(exist_ok=True)

IMAGE_SIZE = 224
SEED = 42

CLASSES = [
    "glioma",
    "meningioma",
    "notumor",
    "pituitary"
]

SPLITS = ["Training", "Validation"]

EXPERIMENTS = [
    "P0_Original",
    "P1_Resize",
    "P2_Normalization",
    "P3_CLAHE",
    "P4_Smoothing",
    "P5_Combined"
]

EXTENSIONS = {
    ".jpg", ".jpeg", ".png",
    ".bmp", ".tif", ".tiff", ".webp"
}

FEATURES = [
    "width",
    "height",
    "aspect_ratio",
    "mean_intensity",
    "contrast",
    "sharpness",
    "bright_ratio",
    "dark_ratio",
    "background_ratio",
    "entropy",
    "percentile_10",
    "percentile_25",
    "percentile_50",
    "percentile_75",
    "percentile_90",
    "intensity_range"
]

clahe = cv2.createCLAHE(
    clipLimit=2.0,
    tileGridSize=(8, 8)
)

print("=" * 60)
print("BRAINVITA - Controlled Preprocessing")
print("=" * 60)


# ==================================================
# 2. PREPROCESSING FUNCTIONS
# ==================================================

def standard_resize(image):

    h, w = image.shape

    scale = IMAGE_SIZE / max(h, w)

    new_w = max(1, round(w * scale))
    new_h = max(1, round(h * scale))

    interpolation = (
        cv2.INTER_AREA
        if scale < 1
        else cv2.INTER_LINEAR
    )

    resized = cv2.resize(
        image,
        (new_w, new_h),
        interpolation=interpolation
    )

    canvas = np.zeros(
        (IMAGE_SIZE, IMAGE_SIZE),
        dtype=np.uint8
    )

    x = (IMAGE_SIZE - new_w) // 2
    y = (IMAGE_SIZE - new_h) // 2

    canvas[
        y:y + new_h,
        x:x + new_w
    ] = resized

    return canvas


def normalize_intensity(image):

    foreground = image[image > 0]

    if foreground.size == 0:
        return image.copy()

    low, high = np.percentile(
        foreground, [1, 99]
    )

    if high <= low:
        return image.copy()

    normalized = (
        image.astype(np.float32) - low
    ) / (high - low)

    normalized = np.clip(
        normalized, 0, 1
    )

    normalized = (
        normalized * 255
    ).astype(np.uint8)

    normalized[image == 0] = 0

    return normalized


def apply_clahe(image):

    enhanced = clahe.apply(image)

    enhanced[image == 0] = 0

    return enhanced


def smooth_image(image):

    return cv2.GaussianBlur(
        image,
        (3, 3),
        sigmaX=0.6
    )


def generate_variants(image):

    resized = standard_resize(image)

    normalized = normalize_intensity(
        resized
    )

    enhanced = apply_clahe(normalized)

    return {
        "P0_Original": image,
        "P1_Resize": resized,
        "P2_Normalization": normalized,
        "P3_CLAHE": enhanced,
        "P4_Smoothing": smooth_image(
            normalized
        ),
        "P5_Combined": smooth_image(
            enhanced
        )
    }


# ==================================================
# 3. STATISTICAL FEATURE EXTRACTION
# ==================================================

def extract_features(image):

    h, w = image.shape

    histogram = np.bincount(
        image.ravel(),
        minlength=256
    ).astype(np.float64)

    probabilities = histogram / image.size

    probabilities = probabilities[
        probabilities > 0
    ]

    entropy = -np.sum(
        probabilities
        * np.log2(probabilities)
    )

    percentiles = np.percentile(
        image,
        [10, 25, 50, 75, 90]
    )

    return {
        "width": w,
        "height": h,
        "aspect_ratio": w / h,

        "mean_intensity":
            float(image.mean()),

        "contrast":
            float(image.std()),

        "sharpness":
            float(
                cv2.Laplacian(
                    image,
                    cv2.CV_64F
                ).var()
            ),

        "bright_ratio":
            float(np.mean(image > 200)),

        "dark_ratio":
            float(np.mean(image < 30)),

        "background_ratio":
            float(np.mean(image < 10)),

        "entropy":
            float(entropy),

        "percentile_10": percentiles[0],
        "percentile_25": percentiles[1],
        "percentile_50": percentiles[2],
        "percentile_75": percentiles[3],
        "percentile_90": percentiles[4],

        "intensity_range":
            float(image.max())
            - float(image.min())
    }


# ==================================================
# 4. GENERATE VISUAL PREVIEWS
# ==================================================

def save_preview(label, samples):

    fig, axes = plt.subplots(
        len(samples),
        len(EXPERIMENTS),
        figsize=(18, 3 * len(samples)),
        squeeze=False
    )

    for row, path in enumerate(samples):

        image = cv2.imread(
            str(path),
            cv2.IMREAD_GRAYSCALE
        )

        if image is None:
            continue

        variants = generate_variants(image)

        for col, name in enumerate(EXPERIMENTS):

            processed = variants[name]

            sharpness = cv2.Laplacian(
                processed,
                cv2.CV_64F
            ).var()

            ax = axes[row, col]

            ax.imshow(
                processed,
                cmap="gray",
                vmin=0,
                vmax=255
            )

            ax.set_title(
                f"{name}\n"
                f"Sharpness: {sharpness:.1f}",
                fontsize=9
            )

            ax.axis("off")

    fig.suptitle(
        f"BRAINVITA - {label.upper()} "
        "Preprocessing Comparison"
    )

    plt.tight_layout()

    plt.savefig(
        PREVIEWS / f"{label}_comparison.png",
        dpi=150
    )

    plt.close()


# ==================================================
# 5. PROCESS TRAINING AND VALIDATION
# ==================================================

records = {
    name: []
    for name in EXPERIMENTS
}

rng = np.random.default_rng(SEED)

processed_count = 0

for split in SPLITS:

    for label in CLASSES:

        folder = DATASET / split / label

        paths = sorted([
            p for p in folder.rglob("*")
            if p.is_file()
            and p.suffix.lower() in EXTENSIONS
        ])

        print(
            f"\nProcessing {split}/{label}"
        )

        print("Images:", len(paths))

        if split == "Training" and paths:

            indices = rng.choice(
                len(paths),
                size=min(4, len(paths)),
                replace=False
            )

            save_preview(
                label,
                [paths[i] for i in indices]
            )

        for path in paths:

            image = cv2.imread(
                str(path),
                cv2.IMREAD_GRAYSCALE
            )

            if image is None:

                raise RuntimeError(
                    f"Unreadable image: {path}"
                )

            variants = generate_variants(image)

            for name, processed in variants.items():

                row = extract_features(processed)

                row.update({
                    "path": str(
                        path.relative_to(DATASET)
                    ),
                    "split": split,
                    "class": label,

                    "binary_class": (
                        "notumor"
                        if label == "notumor"
                        else "tumor"
                    )
                })

                records[name].append(row)

            processed_count += 1

            if processed_count % 500 == 0:

                print(
                    "Total processed:",
                    processed_count
                )

print("\nTotal images:", processed_count)

assert processed_count == 5529, (
    "Unexpected dataset size"
)


# ==================================================
# 6. TRAIN STATISTICAL CLASSIFIERS
# ==================================================

results = []
statistics = []

TASKS = {
    "binary": "binary_class",
    "multiclass": "class"
}

for name in EXPERIMENTS:

    print("\n" + "=" * 60)
    print(name)
    print("=" * 60)

    df = pd.DataFrame(records[name])

    df.to_csv(
        OUTPUT / f"{name}_features.csv",
        index=False
    )

    train = df[
        df["split"] == "Training"
    ]

    val = df[
        df["split"] == "Validation"
    ]

    assert len(train) == 4552
    assert len(val) == 977

    medians = train.groupby("class")[
        FEATURES
    ].median().reset_index()

    medians["experiment"] = name

    statistics.append(medians)

    print("\nTraining feature medians:")

    print(
        medians[[
            "class",
            "width",
            "height",
            "sharpness",
            "mean_intensity",
            "contrast"
        ]].round(4).to_string(index=False)
    )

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
            train[FEATURES],
            train[target]
        )

        predictions = model.predict(
            val[FEATURES]
        )

        accuracy = accuracy_score(
            val[target],
            predictions
        )

        balanced = balanced_accuracy_score(
            val[target],
            predictions
        )

        macro_f1 = f1_score(
            val[target],
            predictions,
            average="macro"
        )

        results.append({
            "experiment": name,
            "task": task,
            "accuracy": accuracy,
            "balanced_accuracy": balanced,
            "macro_f1": macro_f1
        })

        print(f"\nTask: {task}")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Balanced accuracy: {balanced:.4f}")
        print(f"Macro F1: {macro_f1:.4f}")


# ==================================================
# 7. SAVE RESULTS
# ==================================================

results_df = pd.DataFrame(results)

results_df.to_csv(
    OUTPUT / "preprocessing_results.csv",
    index=False
)

stats_df = pd.concat(
    statistics,
    ignore_index=True
)

stats_df.to_csv(
    OUTPUT / "class_feature_medians.csv",
    index=False
)

comparison = results_df.pivot(
    index="experiment",
    columns="task",
    values="balanced_accuracy"
)

comparison = comparison.reindex(
    EXPERIMENTS
)

print("\n" + "=" * 60)
print("FINAL PREPROCESSING RESULTS")
print("=" * 60)

print(
    results_df.round(4).to_string(index=False)
)

print("\nBALANCED ACCURACY COMPARISON (%)")

print(
    (comparison * 100).round(2)
)


# ==================================================
# 8. CLASSIFICATION COMPARISON GRAPH
# ==================================================

ax = (comparison * 100).plot(
    kind="bar",
    figsize=(13, 7)
)

for container in ax.containers:

    ax.bar_label(
        container,
        fmt="%.2f%%",
        fontsize=9,
        padding=3
    )

ax.set_ylim(0, 110)

ax.set_ylabel(
    "Balanced Accuracy (%)"
)

ax.set_title(
    "BRAINVITA - Controlled Preprocessing"
)

plt.xticks(rotation=20)
plt.tight_layout()

plt.savefig(
    OUTPUT / "preprocessing_comparison.png",
    dpi=200
)

plt.close()


# ==================================================
# 9. SHARPNESS COMPARISON GRAPH
# ==================================================

sharpness = stats_df.pivot(
    index="experiment",
    columns="class",
    values="sharpness"
)

sharpness = sharpness.reindex(
    EXPERIMENTS
)

ax = np.log10(
    sharpness + 1
).plot(
    kind="bar",
    figsize=(13, 7)
)

ax.set_ylabel(
    "log10(Median Sharpness + 1)"
)

ax.set_title(
    "BRAINVITA - Sharpness After Preprocessing"
)

plt.xticks(rotation=20)
plt.tight_layout()

plt.savefig(
    OUTPUT / "sharpness_comparison.png",
    dpi=200
)

plt.close()


# ==================================================
# 10. FINAL SUMMARY
# ==================================================

print("\n" + "=" * 60)
print("CONTROLLED PREPROCESSING COMPLETED")
print("=" * 60)

print("\nImages processed:", processed_count)
print("Preprocessing configurations:", len(EXPERIMENTS))
print("Classification experiments:", len(results_df))

print("\nReports saved to:")
print(OUTPUT)

print("\nTesting partition was not accessed.")
print("No dataset images were modified.")
print("No existing model files were modified.")
print("No new trained models were saved.")
