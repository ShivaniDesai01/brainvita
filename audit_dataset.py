import hashlib
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("WebAgg")

import matplotlib.pyplot as plt
from PIL import Image, ImageOps

# ==========================================
# 1. CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parent

DATASET = ROOT / "cleaned_dataset"
RESULTS = ROOT / "results" / "dataset_audit"
FN_DIR = ROOT / "results" / "false_negatives"

RESULTS.mkdir(parents=True, exist_ok=True)

CLASSES = [
    "glioma",
    "meningioma",
    "notumor",
    "pituitary"
]

SPLITS = ["Training", "Testing"]

EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp"
}

SEED = 42

print("\nBRAINVITA - Dataset Quality Audit")
print("=" * 60)

# ==========================================
# 2. LOAD FALSE NEGATIVE RECORDS
# ==========================================

false_negative_names = set()

for csv_file in FN_DIR.rglob("*.csv"):

    df = pd.read_csv(csv_file)

    if "tumor_score" not in df.columns:
        continue

    possible_columns = [
        "image_path",
        "filename",
        "image_name",
        "file_name",
        "image",
        "path"
    ]

    for column in possible_columns:

        if column in df.columns:

            false_negative_names.update(
                Path(str(value)).name
                for value in df[column].dropna()
            )

            break

print(
    "False-negative records found:",
    len(false_negative_names)
)

if len(false_negative_names) != 73:
    print(
        "WARNING: Expected 73 false-negative "
        "records. Check CSV columns."
    )

# ==========================================
# 3. IMAGE QUALITY ANALYSIS
# ==========================================

def analyze_image(path, category, split):

    with Image.open(path) as source:

        original_mode = source.mode
        original_format = source.format

        image = ImageOps.exif_transpose(
            source
        ).convert("L")

        gray = np.array(image)

    height, width = gray.shape

    mean_intensity = np.mean(gray)
    contrast = np.std(gray)

    # Standardized size for sharpness comparison

    resized = cv2.resize(
        gray,
        (224, 224)
    )

    sharpness = cv2.Laplacian(
        resized,
        cv2.CV_64F
    ).var()

    bright_ratio = np.mean(gray >= 230)
    dark_ratio = np.mean(gray <= 15)

    # Exact file duplication detection

    file_hash = hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

    # Identical decoded grayscale pixels

    pixel_hash = hashlib.sha256(
        str(gray.shape).encode()
        + gray.tobytes()
    ).hexdigest()

    return {

        "image_path": str(path),
        "filename": path.name,

        "class": category,
        "split": split,

        "width": width,
        "height": height,

        "aspect_ratio": width / height,

        "mean_intensity": mean_intensity,
        "contrast": contrast,
        "sharpness": sharpness,

        "bright_ratio": bright_ratio,
        "dark_ratio": dark_ratio,

        "original_mode": original_mode,
        "original_format": original_format,

        "file_hash": file_hash,
        "pixel_hash": pixel_hash,

        "false_negative": (
            split == "Testing"
            and path.name in false_negative_names
        ),

        "modality": "Unverified"
    }


# ==========================================
# 4. AUDIT ENTIRE DATASET
# ==========================================

records = []
corrupted = []

for split in SPLITS:

    for category in CLASSES:

        folder = DATASET / split / category

        if not folder.is_dir():
            raise FileNotFoundError(folder)

        files = sorted([
            path for path in folder.iterdir()
            if path.is_file()
            and path.suffix.lower() in EXTENSIONS
        ])

        print(
            f"\nAnalyzing {split}/{category}"
        )

        print("Images:", len(files))

        for path in files:

            try:

                result = analyze_image(
                    path,
                    category,
                    split
                )

                records.append(result)

            except Exception as error:

                corrupted.append({
                    "image_path": str(path),
                    "error": str(error)
                })


audit_df = pd.DataFrame(records)

audit_df.to_csv(
    RESULTS / "image_quality_audit.csv",
    index=False
)

pd.DataFrame(
    corrupted,
    columns=["image_path", "error"]
).to_csv(
    RESULTS / "corrupted_images.csv",
    index=False
)

print("\nTotal readable images:", len(audit_df))
print("Unreadable images:", len(corrupted))

# ==========================================
# 5. DUPLICATE IMAGE DETECTION
# ==========================================

duplicates = audit_df[
    audit_df.duplicated(
        "pixel_hash",
        keep=False
    )
].sort_values("pixel_hash")

duplicates.to_csv(
    RESULTS / "duplicate_images.csv",
    index=False
)

cross_split_hashes = (
    audit_df.groupby("pixel_hash")["split"]
    .nunique()
)

cross_split_hashes = cross_split_hashes[
    cross_split_hashes > 1
].index

leakage = audit_df[
    audit_df["pixel_hash"].isin(
        cross_split_hashes
    )
]

leakage.to_csv(
    RESULTS / "cross_split_duplicates.csv",
    index=False
)

# Detect identical images with different labels

conflicting_hashes = (
    audit_df.groupby("pixel_hash")["class"]
    .nunique()
)

conflicting_hashes = conflicting_hashes[
    conflicting_hashes > 1
].index

conflicts = audit_df[
    audit_df["pixel_hash"].isin(
        conflicting_hashes
    )
]

conflicts.to_csv(
    RESULTS / "label_conflicts.csv",
    index=False
)

print("\nDUPLICATE ANALYSIS")
print("=" * 60)

print(
    "Images belonging to duplicate groups:",
    len(duplicates)
)

print(
    "Cross-split duplicate images:",
    len(leakage)
)

print(
    "Images with conflicting labels:",
    len(conflicts)
)

# ==========================================
# 6. DATASET STATISTICS
# ==========================================

metrics = [
    "width",
    "height",
    "aspect_ratio",
    "mean_intensity",
    "contrast",
    "sharpness",
    "bright_ratio",
    "dark_ratio"
]

summary = audit_df.groupby(
    ["split", "class"]
)[metrics].mean()

summary.to_csv(
    RESULTS / "dataset_statistics.csv"
)

print("\nDATASET STATISTICS")
print("=" * 60)

print(summary.round(3).to_string())

# ==========================================
# 7. TRAINING VS TESTING COMPARISON
# ==========================================

comparison_metrics = [
    "mean_intensity",
    "contrast",
    "sharpness",
    "bright_ratio"
]

titles = [
    "Mean Pixel Intensity",
    "Image Contrast",
    "Image Sharpness",
    "Bright Pixel Ratio"
]

fig, axes = plt.subplots(
    2, 2,
    figsize=(13, 9)
)

for ax, metric, title in zip(
    axes.flat,
    comparison_metrics,
    titles
):

    training = audit_df[
        audit_df["split"] == "Training"
    ][metric]

    testing = audit_df[
        audit_df["split"] == "Testing"
    ][metric]

    ax.boxplot(
        [training, testing],
        tick_labels=["Training", "Testing"],
        showfliers=False
    )

    ax.set_title(title)
    ax.grid(alpha=0.25)

fig.suptitle(
    "BRAINVITA - Dataset Distribution Comparison"
)

plt.tight_layout()

plt.savefig(
    RESULTS / "dataset_distribution.png",
    dpi=200
)

# ==========================================
# 8. FALSE NEGATIVE COMPARISON
# ==========================================

fn_df = audit_df[
    audit_df["false_negative"]
].copy()

fn_df.to_csv(
    RESULTS / "false_negative_quality.csv",
    index=False
)

print("\nFALSE NEGATIVE QUALITY ANALYSIS")
print("=" * 60)

print("Matched false negatives:", len(fn_df))

if not fn_df.empty:

    detected_df = audit_df[
        (audit_df["split"] == "Testing")
        & (audit_df["class"].isin(
            ["glioma", "meningioma"]
        ))
        & (~audit_df["false_negative"])
    ]

    if len(fn_df) == 73 and not detected_df.empty:

        comparison = pd.DataFrame({

            "Tumor Detected":
                detected_df[metrics].mean(),

            "False Negatives":
                fn_df[metrics].mean()
        })

        comparison["Difference"] = (
            comparison["False Negatives"]
            - comparison["Tumor Detected"]
        )

        comparison.to_csv(
            RESULTS / "false_negative_comparison.csv"
        )

        print(
            comparison.round(4).to_string()
        )

        fig, axes = plt.subplots(
            2, 2,
            figsize=(13, 9)
        )

        for ax, metric, title in zip(
            axes.flat,
            comparison_metrics,
            titles
        ):

            ax.boxplot(
                [
                    detected_df[metric],
                    fn_df[metric]
                ],
                tick_labels=[
                    "Tumor Detected",
                    "False Negatives"
                ],
                showfliers=False
            )

            ax.set_title(title)
            ax.grid(alpha=0.25)

        fig.suptitle(
            "BRAINVITA - False Negative "
            "Quality Comparison"
        )

        plt.tight_layout()

        plt.savefig(
            RESULTS / "false_negative_comparison.png",
            dpi=200
        )

# ==========================================
# 9. GENERATE IMAGE CONTACT SHEETS
# ==========================================

def create_contact_sheets(
    dataframe,
    name,
    images_per_page=24
):

    dataframe = dataframe.reset_index(
        drop=True
    )

    for start in range(
        0,
        len(dataframe),
        images_per_page
    ):

        page = dataframe.iloc[
            start:start + images_per_page
        ]

        fig, axes = plt.subplots(
            4, 6,
            figsize=(18, 12)
        )

        for ax in axes.flat:
            ax.axis("off")

        for ax, (_, row) in zip(
            axes.flat,
            page.iterrows()
        ):

            with Image.open(
                row["image_path"]
            ) as image:

                ax.imshow(
                    image.convert("L"),
                    cmap="gray"
                )

            ax.set_title(
                f"{row['filename']}\n"
                f"{row['class']}",
                fontsize=9
            )

        page_number = (
            start // images_per_page + 1
        )

        fig.suptitle(
            f"BRAINVITA - {name} "
            f"(Page {page_number})",
            fontsize=16
        )

        plt.tight_layout()

        plt.savefig(
            RESULTS /
            f"{name}_{page_number}.png",
            dpi=160
        )

        plt.close(fig)


# All missed tumor images

if not fn_df.empty:

    create_contact_sheets(
        fn_df.sort_values(
            ["class", "filename"]
        ),
        "false_negatives"
    )

# Random samples from every class and split

for split in SPLITS:

    for category in CLASSES:

        subset = audit_df[
            (audit_df["split"] == split)
            & (audit_df["class"] == category)
        ]

        if not subset.empty:

            sample = subset.sample(
                n=min(24, len(subset)),
                random_state=SEED
            )

            create_contact_sheets(
                sample,
                f"{split}_{category}"
            )

# ==========================================
# 10. MANUAL MODALITY REVIEW TEMPLATE
# ==========================================

review_df = audit_df[[
    "filename",
    "image_path",
    "split",
    "class",
    "false_negative",
    "modality"
]].copy()

review_df["review_status"] = "Pending"
review_df["reviewer_notes"] = ""

review_df.to_csv(
    RESULTS / "modality_review.csv",
    index=False
)

# ==========================================
# 11. FINAL SUMMARY
# ==========================================

print("\n" + "=" * 60)
print("DATASET AUDIT COMPLETED")
print("=" * 60)

print("Readable images:", len(audit_df))
print("Unreadable images:", len(corrupted))
print("Duplicate images:", len(duplicates))
print("Cross-split duplicates:", len(leakage))
print("Conflicting labels:", len(conflicts))
print("Matched false negatives:", len(fn_df))

print("\nResults saved to:")
print(RESULTS)

print("\nNo dataset images were modified.")
print("Original models remain unchanged.")

print("\nOpen the WebAgg URL in your browser.")
print("Press Ctrl+C when finished.")

plt.show(block=True)