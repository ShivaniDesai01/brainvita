"""
BRAINVITA
Phase 30.1.4
Visual Augmentation Verification

Training partition only.
No model inference.
No dataset modification.
"""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from preprocessing import (
    CLASSES,
    preprocess_image
)

from acquisition_augmentation import (
    EXPERIMENTS,
    prepare_augmented_input,
    degrade_resolution,
    gaussian_blur,
    gaussian_noise,
    jpeg_compression,
    gamma_correction,
    contrast_variation
)


# ==================================================
# 1. CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parent

DATASET = ROOT / "reconstructed_dataset"

OUTPUT = (
    ROOT
    / "results"
    / "augmentation_audit"
    / "visual"
)

OUTPUT.mkdir(
    parents=True,
    exist_ok=True
)

METADATA = (
    ROOT
    / "results"
    / "acquisition_audit"
    / "screening"
    / "acquisition_features.csv"
)

SEED = 42

rng = np.random.default_rng(SEED)

COLUMN_NAMES = [
    "Original",
    "P2 Baseline",
    "E1 Acquisition",
    "E2 Intensity",
    "E3 Combined",
    "E3 Difference"
]


# ==================================================
# 2. LOAD TRAINING METADATA
# ==================================================

metadata = pd.read_csv(METADATA)

metadata = metadata[
    metadata["split"] == "Training"
].copy()

assert len(metadata) == 4552
assert metadata["path"].is_unique

assert metadata["path"].str.startswith(
    "Training/"
).all()

print("=" * 70)
print("BRAINVITA - VISUAL AUGMENTATION AUDIT")
print("=" * 70)

print("Training images:", len(metadata))


# ==================================================
# 3. SELECT REPRESENTATIVE IMAGES
# ==================================================

def select_images(label):

    group = metadata[
        metadata["class"] == label
    ].copy()

    low = group[
        group["max_dimension"] <= 256
    ]

    standard = group[
        (group["max_dimension"] > 384)
        & (group["max_dimension"] <= 512)
    ]

    selected = []

    if len(low):

        selected.append(
            low.sample(
                n=min(2, len(low)),
                random_state=SEED
            )
        )

    if len(standard):

        selected.append(
            standard.sample(
                n=min(2, len(standard)),
                random_state=SEED
            )
        )

    chosen = pd.concat(selected)

    remaining = group[
        ~group["path"].isin(chosen["path"])
    ]

    # Include a bright example and a high-contrast example.

    bright = remaining.nlargest(1, "mean")

    chosen = pd.concat([chosen, bright])

    remaining = remaining[
        ~remaining["path"].isin(bright["path"])
    ]

    contrast = remaining.nlargest(1, "std")

    chosen = pd.concat([chosen, contrast])

    if len(chosen) < 6:

        remaining = group[
            ~group["path"].isin(chosen["path"])
        ]

        extra = remaining.sample(
            n=6 - len(chosen),
            random_state=SEED
        )

        chosen = pd.concat([chosen, extra])

    assert chosen["path"].is_unique

    return chosen.reset_index(drop=True)


# ==================================================
# 4. SAFE IMAGE LOADING
# ==================================================

def read_training_image(relative_path):

    path = (DATASET / relative_path).resolve()

    training_root = (
        DATASET / "Training"
    ).resolve()

    if not path.is_relative_to(training_root):
        raise RuntimeError(
            "Non-training image requested"
        )

    image = cv2.imread(
        str(path),
        cv2.IMREAD_GRAYSCALE
    )

    if image is None:
        raise RuntimeError(
            f"Unreadable image: {path}"
        )

    return image


# ==================================================
# 5. SELECT A VISIBLY CHANGED EXAMPLE
# ==================================================

def generate_changed_example(
    image,
    experiment,
    seed
):

    baseline = preprocess_image(
        image,
        "P2_Normalization"
    )

    for attempt in range(100):

        current_seed = seed + attempt

        output = prepare_augmented_input(
            image,
            experiment,
            seed=current_seed,
            training=True
        )

        output = output[:, :, 0].astype(
            np.uint8
        )

        difference = cv2.absdiff(
            baseline,
            output
        )

        if difference.mean() >= 1.0:

            return output, current_seed

    raise RuntimeError(
        f"No visible change found: {experiment}"
    )


# ==================================================
# 6. DISPLAY HELPER
# ==================================================

def display_image(
    ax,
    image,
    title=None,
    difference=False
):

    if difference:

        ax.imshow(
            image,
            cmap="inferno",
            vmin=0,
            vmax=80
        )

    else:

        ax.imshow(
            image,
            cmap="gray",
            vmin=0,
            vmax=255
        )

    if title:

        ax.set_title(
            title,
            fontsize=11,
            fontweight="bold"
        )

    ax.set_xticks([])
    ax.set_yticks([])

    for spine in ax.spines.values():
        spine.set_visible(False)


# ==================================================
# 7. CLASS-WISE VISUAL AUDIT
# ==================================================

records = []

for class_index, label in enumerate(CLASSES):

    print(f"\nProcessing: {label}")

    selected = select_images(label)

    fig, axes = plt.subplots(
        6,
        6,
        figsize=(19, 19)
    )

    fig.suptitle(
        f"BRAINVITA - {label.upper()} "
        "| Augmentation Visual Audit",
        fontsize=18,
        fontweight="bold"
    )

    for row, item in selected.iterrows():

        image = read_training_image(
            item["path"]
        )

        h, w = image.shape

        baseline = preprocess_image(
            image,
            "P2_Normalization"
        )

        seed = (
            100000
            + class_index * 10000
            + row * 1000
        )

        e1, seed1 = generate_changed_example(
            image,
            "E1_Resolution",
            seed
        )

        e2, seed2 = generate_changed_example(
            image,
            "E2_Intensity",
            seed + 200
        )

        e3, seed3 = generate_changed_example(
            image,
            "E3_Combined",
            seed + 400
        )

        difference = cv2.absdiff(
            baseline,
            e3
        )

        images = [
            image,
            baseline,
            e1,
            e2,
            e3,
            difference
        ]

        for col, current in enumerate(images):

            display_image(
                axes[row, col],
                current,
                COLUMN_NAMES[col]
                if row == 0 else None,
                difference=(col == 5)
            )

        axes[row, 0].set_ylabel(
            f"{w} x {h}\n"
            f"{Path(item['path']).stem}",
            fontsize=8
        )

        axes[row, 5].set_xlabel(
            f"MAE: {difference.mean():.2f}",
            fontsize=10
        )

        records.append({
            "path": item["path"],
            "class": label,
            "width": w,
            "height": h,
            "seed_e1": seed1,
            "seed_e2": seed2,
            "seed_e3": seed3,
            "mae_e1": cv2.absdiff(
                baseline, e1
            ).mean(),
            "mae_e2": cv2.absdiff(
                baseline, e2
            ).mean(),
            "mae_e3": difference.mean()
        })

    plt.tight_layout(
        rect=[0, 0, 1, 0.965]
    )

    filename = (
        f"{class_index + 1:02d}_{label}.png"
    )

    fig.savefig(
        OUTPUT / filename,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Saved:", filename)


# ==================================================
# 8. INDIVIDUAL TRANSFORMATION AUDIT
# ==================================================

print("\nGenerating individual transformation sheet...")

transformations = [
    "P2 Baseline",
    "Resolution",
    "Blur",
    "Noise",
    "JPEG",
    "Gamma",
    "Contrast"
]

fig, axes = plt.subplots(
    4,
    7,
    figsize=(22, 13)
)

fig.suptitle(
    "BRAINVITA - Individual Augmentation Effects",
    fontsize=18,
    fontweight="bold"
)

for row, label in enumerate(CLASSES):

    group = metadata[
        (metadata["class"] == label)
        & (metadata["max_dimension"] > 384)
        & (metadata["max_dimension"] <= 512)
    ]

    item = group.sample(
        n=1,
        random_state=SEED
    ).iloc[0]

    image = read_training_image(
        item["path"]
    )

    baseline = preprocess_image(
        image,
        "P2_Normalization"
    )

    transformed = [baseline]

    acquisition_functions = [
        degrade_resolution,
        gaussian_blur,
        gaussian_noise,
        jpeg_compression
    ]

    for index, function in enumerate(
        acquisition_functions
    ):

        local_rng = np.random.default_rng(
            SEED + index
        )

        modified = function(
            image,
            local_rng
        )

        processed = preprocess_image(
            modified,
            "P2_Normalization"
        )

        transformed.append(processed)

    transformed.append(
        gamma_correction(
            baseline,
            np.random.default_rng(101)
        )
    )

    transformed.append(
        contrast_variation(
            baseline,
            np.random.default_rng(102)
        )
    )

    for col, current in enumerate(transformed):

        display_image(
            axes[row, col],
            current,
            transformations[col]
            if row == 0 else None
        )

        difference = cv2.absdiff(
            baseline,
            current
        )

        axes[row, col].set_xlabel(
            f"MAE: {difference.mean():.2f}",
            fontsize=10
        )

    axes[row, 0].set_ylabel(
        label.upper(),
        fontsize=12,
        fontweight="bold"
    )

plt.tight_layout(
    rect=[0, 0, 1, 0.95]
)

fig.savefig(
    OUTPUT / "05_individual_transformations.png",
    dpi=150,
    bbox_inches="tight"
)

plt.close(fig)


# ==================================================
# 9. SAVE VISUAL AUDIT RECORDS
# ==================================================

report = pd.DataFrame(records)

report.to_csv(
    OUTPUT / "visual_audit.csv",
    index=False
)

print("\n" + "=" * 70)
print("VISUAL AUDIT SAMPLE MEAN ABSOLUTE DIFFERENCES")
print("=" * 70)

print(
    report.groupby("class")[
        ["mae_e1", "mae_e2", "mae_e3"]
    ].mean().round(4).to_string()
)

print("\n" + "=" * 70)
print("VISUAL AUDIT COMPLETED")
print("=" * 70)

print("Class comparison images:", len(report))
print("Contact sheets: 5")
print("Output:", OUTPUT)

print("\nTraining partition images only.")
print("Testing partition NOT accessed.")
print("No model inference performed.")
print("No dataset images modified.")
print("=" * 70)