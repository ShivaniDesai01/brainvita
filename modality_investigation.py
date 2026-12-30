
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from PIL import Image

# ==================================================
# 1. CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parent

FEATURES = (
    ROOT / "results"
    / "shortcut_learning_audit"
    / "statistical_features.csv"
)

OUTPUT = (
    ROOT / "results"
    / "modality_investigation"
)

OUTPUT.mkdir(parents=True, exist_ok=True)

CLASSES = [
    "glioma",
    "meningioma",
    "notumor",
    "pituitary"
]

SEED = 42

print("=" * 60)
print("BRAINVITA - Modality Investigation")
print("=" * 60)


# ==================================================
# 2. LOAD TRAINING FEATURES
# ==================================================

df = pd.read_csv(FEATURES)

train = df[
    df["split"] == "Training"
].copy()

print("\nTraining images:", len(train))


# ==================================================
# 3. SHARPNESS DISTRIBUTION
# ==================================================

summary = train.groupby(
    "class"
)["sharpness"].agg(
    count="count",
    mean="mean",
    median="median",
    std="std",
    minimum="min",
    maximum="max",
    p10=lambda x: x.quantile(0.10),
    p25=lambda x: x.quantile(0.25),
    p75=lambda x: x.quantile(0.75),
    p90=lambda x: x.quantile(0.90)
)

summary.to_csv(
    OUTPUT / "sharpness_statistics.csv"
)

print("\nSHARPNESS DISTRIBUTION")
print(summary.round(2).to_string())


# ==================================================
# 4. SHARPNESS BOXPLOT
# ==================================================

values = [
    np.log10(
        train.loc[
            train["class"] == label,
            "sharpness"
        ].to_numpy() + 1
    )
    for label in CLASSES
]

plt.figure(figsize=(10, 6))

plt.boxplot(
    values,
    tick_labels=CLASSES,
    showfliers=True
)

plt.ylabel("log10(Sharpness + 1)")
plt.title("BRAINVITA - Sharpness Distribution")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT / "sharpness_distribution.png",
    dpi=200
)

plt.close()


# ==================================================
# 5. RESOLUTION VS SHARPNESS
# ==================================================

plt.figure(figsize=(10, 7))

for label in CLASSES:

    subset = train[
        train["class"] == label
    ]

    plt.scatter(
        subset["width"],
        np.log10(subset["sharpness"] + 1),
        label=label,
        alpha=0.35,
        s=12
    )

plt.xlabel("Original image width (pixels)")
plt.ylabel("log10(Sharpness + 1)")
plt.title("BRAINVITA - Resolution vs Sharpness")
plt.legend()
plt.tight_layout()

plt.savefig(
    OUTPUT / "resolution_vs_sharpness.png",
    dpi=200
)

plt.close()


# ==================================================
# 6. STRATIFIED VISUAL SAMPLING
# ==================================================

review_records = []

for label in CLASSES:

    subset = train[
        train["class"] == label
    ].sort_values("sharpness")

    # Divide each class into four equally sized
    # sharpness strata.

    strata = np.array_split(
        np.arange(len(subset)), 4
    )

    fig, axes = plt.subplots(
        4, 5,
        figsize=(15, 13)
    )

    for row_index, positions in enumerate(strata):

        stratum = subset.iloc[positions]

        samples = stratum.sample(
            n=min(5, len(stratum)),
            random_state=SEED + row_index
        )

        for ax in axes[row_index]:

            ax.axis("off")

        for col_index, (_, record) in enumerate(
            samples.iterrows()
        ):

            path = ROOT / record["path"]

            with Image.open(path) as img:

                image = img.convert("RGB")

            ax = axes[row_index, col_index]

            ax.imshow(image)

            ax.set_title(
                f"Q{row_index + 1}\n"
                f"{int(record['width'])} x "
                f"{int(record['height'])}\n"
                f"Sharpness: "
                f"{record['sharpness']:.1f}",
                fontsize=9
            )

            review_records.append({
                "path": record["path"],
                "class": label,
                "sharpness_quartile": row_index + 1,
                "sharpness": record["sharpness"],
                "width": record["width"],
                "height": record["height"],
                "suspected_modality": "unreviewed",
                "review_notes": ""
            })

    fig.suptitle(
        f"BRAINVITA - {label.upper()}\n"
        "Low to high sharpness: Q1 to Q4",
        fontsize=16
    )

    plt.tight_layout(
        rect=[0, 0, 1, 0.94]
    )

    plt.savefig(
        OUTPUT / f"{label}_modality_review.png",
        dpi=180
    )

    plt.close()

    print(f"Generated contact sheet: {label}")


# ==================================================
# 7. SAVE REVIEW MANIFEST
# ==================================================

review = pd.DataFrame(review_records)

review.to_csv(
    OUTPUT / "modality_review_manifest.csv",
    index=False
)


# ==================================================
# 8. ADDITIONAL CLASS STATISTICS
# ==================================================

columns = [
    "width",
    "height",
    "sharpness",
    "mean_intensity",
    "contrast",
    "bright_ratio",
    "dark_ratio",
    "entropy"
]

medians = train.groupby(
    "class"
)[columns].median()

medians.to_csv(
    OUTPUT / "class_feature_medians.csv"
)

print("\nCLASS FEATURE MEDIANS")
print(medians.round(4).to_string())


# ==================================================
# 9. FINAL REPORT
# ==================================================

print("\n" + "=" * 60)
print("MODALITY INVESTIGATION REPORTS GENERATED")
print("=" * 60)

print("\nImages selected for visual review:", len(review))

print("\nReview samples by class:")

print(
    review["class"].value_counts()
)

print("\nReports saved to:")
print(OUTPUT)

print("\nNo modality labels were automatically assigned.")
print("Validation and testing images were not opened.")
print("No dataset images were modified.")
print("No model files were modified.")
