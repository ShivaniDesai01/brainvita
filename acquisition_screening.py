from pathlib import Path

import cv2
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt


# ==================================================
# 1. CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parent

DATASET = ROOT / "reconstructed_dataset"

AUDIT = ROOT / "results" / "acquisition_audit"

OUTPUT = AUDIT / "screening"

OUTPUT.mkdir(
    parents=True,
    exist_ok=True
)

CLASSES = [
    "glioma",
    "meningioma",
    "notumor",
    "pituitary"
]

SEED = 42

print("=" * 65)
print("BRAINVITA - ACQUISITION SCREENING")
print("=" * 65)


# ==================================================
# 2. LOAD PREVIOUS METADATA
# ==================================================

df = pd.read_csv(
    AUDIT / "source_metadata.csv"
)

assert len(df) == 5529

assert df["path"].is_unique

assert set(df["split"]) == {
    "Training",
    "Validation"
}

assert set(df["class"]) == set(CLASSES)

assert df["path"].str.startswith(
    ("Training/", "Validation/")
).all()

print("Images:", len(df))


# ==================================================
# 3. SAFE IMAGE LOADING
# ==================================================

def load_image(relative_path):

    path = (DATASET / relative_path).resolve()

    allowed = [
        (DATASET / split).resolve()
        for split in ["Training", "Validation"]
    ]

    if not any(
        path.is_relative_to(folder)
        for folder in allowed
    ):
        raise RuntimeError(
            f"Unexpected path: {path}"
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
# 4. FEATURE EXTRACTION
# ==================================================

def extract_features(image):

    h, w = image.shape

    image_float = image.astype(np.float32)

    # Relative peripheral band

    border_h = max(1, round(h * 0.15))
    border_w = max(1, round(w * 0.15))

    peripheral_mask = np.ones(
        image.shape,
        dtype=bool
    )

    peripheral_mask[
        border_h:h-border_h,
        border_w:w-border_w
    ] = False

    center_mask = ~peripheral_mask

    peripheral = image_float[peripheral_mask]

    center = image_float[center_mask]

    # Histogram-based entropy

    histogram = np.bincount(
        image.ravel(),
        minlength=256
    ).astype(np.float64)

    histogram /= histogram.sum()

    histogram = histogram[histogram > 0]

    entropy = -np.sum(
        histogram * np.log2(histogram)
    )

    # Native-resolution sharpness proxy

    laplacian = cv2.Laplacian(
        image,
        cv2.CV_64F
    )

    # Fixed-size sharpness comparison

    resized = cv2.resize(
        image,
        (224, 224),
        interpolation=(
            cv2.INTER_AREA
            if h >= 224 and w >= 224
            else cv2.INTER_LINEAR
        )
    )

    laplacian_224 = cv2.Laplacian(
        resized,
        cv2.CV_64F
    )

    return {
        "peripheral_mean":
            float(peripheral.mean()),

        "center_mean":
            float(center.mean()),

        "peripheral_white_pct":
            float(100 * np.mean(
                peripheral >= 245
            )),

        "center_white_pct":
            float(100 * np.mean(
                center >= 245
            )),

        "peripheral_bright_pct":
            float(100 * np.mean(
                peripheral >= 220
            )),

        "center_bright_pct":
            float(100 * np.mean(
                center >= 220
            )),

        "peripheral_minus_center":
            float(
                peripheral.mean()
                - center.mean()
            ),

        "p01": np.percentile(image, 1),

        "p05": np.percentile(image, 5),

        "p50": np.percentile(image, 50),

        "p95": np.percentile(image, 95),

        "p99": np.percentile(image, 99),

        "entropy": float(entropy),

        "laplacian_variance":
            float(laplacian.var()),

        "laplacian_224":
            float(laplacian_224.var())
    }


# ==================================================
# 5. PROCESS IMAGES
# ==================================================

records = []

for index, row in enumerate(
    df.itertuples(index=False),
    start=1
):

    image = load_image(row.path)

    features = extract_features(image)

    records.append(features)

    if index % 500 == 0:

        print(
            f"Processed {index}/{len(df)}"
        )

features = pd.DataFrame(records)

df = pd.concat(
    [
        df.reset_index(drop=True),
        features
    ],
    axis=1
)

assert not df.isna().any().any()

df.to_csv(
    OUTPUT / "acquisition_features.csv",
    index=False
)

print("\nFeature extraction completed.")


# ==================================================
# 6. SUMMARY
# ==================================================

columns = [
    "mean",
    "std",
    "white_pct",
    "peripheral_white_pct",
    "center_white_pct",
    "entropy",
    "laplacian_variance",
    "laplacian_224"
]

summary = df.groupby(
    ["split", "class"]
)[columns].mean()

summary.to_csv(
    OUTPUT / "class_summary.csv"
)

print("\nCLASS-WISE MEAN FEATURES")

print(
    summary.round(3).to_string()
)

median_summary = df.groupby(
    ["split", "class"]
)[columns].median()

median_summary.to_csv(
    OUTPUT / "class_medians.csv"
)

print("\nCLASS-WISE MEDIAN FEATURES")

print(
    median_summary.round(3).to_string()
)


# ==================================================
# 7. CONTACT SHEET GENERATOR
# ==================================================

def contact_sheet(
    subset,
    filename,
    heading
):

    subset = subset.reset_index(drop=True)

    if subset.empty:

        print("No images:", filename)
        return

    columns = 4

    rows = int(
        np.ceil(len(subset) / columns)
    )

    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(16, rows * 4.3),
        squeeze=False
    )

    axes = axes.ravel()

    for axis in axes:
        axis.axis("off")

    for i, (_, row) in enumerate(
        subset.iterrows()
    ):

        image = load_image(row["path"])

        name = Path(row["path"]).stem

        axes[i].imshow(
            image,
            cmap="gray",
            vmin=0,
            vmax=255
        )

        axes[i].set_title(
            f"{row['class']} | {row['split']}\n"
            f"{name}\n"
            f"{row['width']}x{row['height']} | "
            f"White={row['white_pct']:.2f}%\n"
            f"Peripheral white="
            f"{row['peripheral_white_pct']:.2f}%",
            fontsize=9
        )

        axes[i].axis("off")

    fig.suptitle(
        heading,
        fontsize=16
    )

    fig.tight_layout(
        rect=[0, 0, 1, 0.97]
    )

    fig.savefig(
        OUTPUT / f"{filename}.png",
        dpi=130,
        bbox_inches="tight"
    )

    plt.close(fig)

    subset.to_csv(
        OUTPUT / f"{filename}.csv",
        index=False
    )

    print(
        f"Saved {filename}: "
        f"{len(subset)} images"
    )


# ==================================================
# 8. SOURCE CHARACTERISTIC SCREENING
# ==================================================

print("\nGENERATING CONTACT SHEETS")

contact_sheet(
    df.nlargest(16, "white_pct"),
    "01_highest_white",
    "Highest Near-White Pixel Percentage"
)

contact_sheet(
    df.nlargest(
        16,
        "peripheral_white_pct"
    ),
    "02_highest_peripheral_white",
    "Highest Peripheral Near-White Percentage"
)

tumors = df[
    df["class"] != "notumor"
]

contact_sheet(
    tumors.nlargest(
        16,
        "peripheral_white_pct"
    ),
    "03_tumor_peripheral_white",
    "Tumor Images - Bright Peripheral Regions"
)

contact_sheet(
    tumors.nlargest(16, "mean"),
    "04_brightest_tumors",
    "Highest Mean Intensity - Tumor Images"
)


# ==================================================
# 9. LOW-RESOLUTION SCREENING
# ==================================================

low = df[
    df["max_dimension"] <= 256
]

for number, label in enumerate(
    CLASSES,
    start=5
):

    subset = low[
        low["class"] == label
    ]

    subset = subset.sample(
        n=min(16, len(subset)),
        random_state=SEED
    )

    contact_sheet(
        subset,
        f"{number:02d}_low_resolution_{label}",
        f"Low Resolution - {label}"
    )


# ==================================================
# 10. REPRESENTATIVE CONTROL IMAGES
# ==================================================

controls = []

for label in CLASSES:

    subset = df[
        (df["class"] == label)
        & (df["max_dimension"] > 384)
        & (df["max_dimension"] <= 512)
    ]

    sample = subset.sample(
        n=min(4, len(subset)),
        random_state=SEED
    )

    controls.append(sample)

contact_sheet(
    pd.concat(
        controls,
        ignore_index=True
    ),
    "09_standard_resolution_controls",
    "Random 385-512 Pixel Reference Images"
)


# ==================================================
# 11. KNOWN FALSE NEGATIVES
# ==================================================

targets = [
    "Testing_Te-gl_204.jpg",
    "Testing_Te-gl_372.jpg",
    "Training_Tr-me_202.jpg",
    "Testing_Te-me_296.jpg"
]

fn = df[
    (df["split"] == "Validation")
    & df["path"].map(
        lambda x: Path(x).name in targets
    )
]

assert len(fn) == 4

contact_sheet(
    fn,
    "10_baseline_false_negatives",
    "Known P2 Baseline False Negatives"
)

print("\nFALSE NEGATIVE FEATURES")

print(
    fn[
        ["path"] + columns
    ].round(4).to_string(index=False)
)


# ==================================================
# 12. TRAINING DISTRIBUTION PERCENTILES
# ==================================================

percentile_records = []

for _, row in fn.iterrows():

    reference = df[
        (df["split"] == "Training")
        & (df["class"] == row["class"])
    ]

    record = {
        "path": row["path"],
        "class": row["class"]
    }

    for feature in columns + [
        "max_dimension"
    ]:

        values = reference[
            feature
        ].to_numpy()

        value = row[feature]

        percentile = 100 * (
            np.mean(values < value)
            + 0.5 * np.mean(values == value)
        )

        record[
            f"{feature}_percentile"
        ] = percentile

    percentile_records.append(record)

percentiles = pd.DataFrame(
    percentile_records
)

percentiles.to_csv(
    OUTPUT / "fn_training_percentiles.csv",
    index=False
)

print("\nFALSE NEGATIVE TRAINING PERCENTILES")

print(
    percentiles.round(2).to_string(index=False)
)


# ==================================================
# 13. COMPLETION
# ==================================================

print("\n" + "=" * 65)
print("ACQUISITION SCREENING COMPLETED")
print("Images processed:", len(df))
print("Output:", OUTPUT)
print("Testing partition NOT accessed.")
print("No images modified or deleted.")
print("=" * 65)
