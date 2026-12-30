import hashlib
from pathlib import Path
from collections import defaultdict

import imagehash
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from PIL import Image, ImageOps
from itertools import combinations

# ============================================================
# CONFIGURATION
# ============================================================

DATASET_DIR = Path("dataset")
OUTPUT_DIR = Path("results/advanced_dataset_audit")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CONTACT_DIR = OUTPUT_DIR / "contact_sheets"
CONTACT_DIR.mkdir(exist_ok=True)

CLASSES = [
    "glioma",
    "meningioma",
    "notumor",
    "pituitary"
]

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

PHASH_THRESHOLD = 6
DHASH_THRESHOLD = 8

MAX_VISUAL_PAIRS = 100

print("BRAINVITA - Advanced Dataset Audit")
print("=" * 60)

# ============================================================
# VALIDATE DATASET
# ============================================================

for split in ["Training", "Testing"]:
    for label in CLASSES:
        folder = DATASET_DIR / split / label

        if not folder.is_dir():
            raise FileNotFoundError(
                f"Dataset folder not found: {folder}"
            )

# ============================================================
# IMAGE HASHING
# ============================================================

records = []
augmented_images = []
unreadable_images = []

for split in ["Training", "Testing"]:

    for label in CLASSES:

        folder = DATASET_DIR / split / label

        files = sorted(
            p for p in folder.iterdir()
            if p.suffix.lower() in EXTENSIONS
        )

        print(f"\nProcessing {split}/{label}")
        print(f"Images: {len(files)}")

        for path in files:

            try:
                with Image.open(path) as img:
                    img = ImageOps.exif_transpose(img)
                    img = img.convert("L")

                    phash = imagehash.phash(img)
                    dhash = imagehash.dhash(img)

                sha256 = hashlib.sha256(
                    path.read_bytes()
                ).hexdigest()

                record = {
                    "path": str(path),
                    "filename": path.name,
                    "split": split,
                    "class": label,
                    "sha256": sha256,
                    "phash": int(str(phash), 16),
                    "dhash": int(str(dhash), 16)
                }

                records.append(record)

                if "aug" in path.stem.lower():
                    augmented_images.append({
                        "path": str(path),
                        "filename": path.name,
                        "split": split,
                        "class": label
                    })

            except Exception as e:

                unreadable_images.append({
                    "path": str(path),
                    "error": str(e)
                })

print("\nTotal readable images:", len(records))
print("Unreadable images:", len(unreadable_images))

# ============================================================
# EXACT DUPLICATE DETECTION
# ============================================================

hash_groups = defaultdict(list)

for record in records:
    hash_groups[record["sha256"]].append(record)

exact_duplicates = []

for group in hash_groups.values():

    if len(group) > 1:

        for a, b in combinations(group, 2):

            exact_duplicates.append({
                "image_1": a["path"],
                "image_2": b["path"],
                "split_1": a["split"],
                "split_2": b["split"],
                "class_1": a["class"],
                "class_2": b["class"]
            })

print("\nExact duplicate pairs:", len(exact_duplicates))

# ============================================================
# PERCEPTUAL DUPLICATE DETECTION
# ============================================================

print("\nSearching for near-duplicate images...")
print("This may take a few minutes.")

near_duplicates = []
distance_distribution = np.zeros(65, dtype=np.int64)

total = len(records)

for i in range(total):

    a = records[i]

    if i % 500 == 0:
        print(f"Compared {i}/{total} images")

    for j in range(i + 1, total):

        b = records[j]

        phash_distance = (
            a["phash"] ^ b["phash"]
        ).bit_count()

        distance_distribution[phash_distance] += 1

        if phash_distance > PHASH_THRESHOLD:
            continue

        dhash_distance = (
            a["dhash"] ^ b["dhash"]
        ).bit_count()

        if dhash_distance > DHASH_THRESHOLD:
            continue

        near_duplicates.append({
            "image_1": a["path"],
            "image_2": b["path"],
            "filename_1": a["filename"],
            "filename_2": b["filename"],
            "split_1": a["split"],
            "split_2": b["split"],
            "class_1": a["class"],
            "class_2": b["class"],
            "phash_distance": phash_distance,
            "dhash_distance": dhash_distance,
            "cross_split": a["split"] != b["split"],
            "conflicting_labels": a["class"] != b["class"],
            "exact_match": a["sha256"] == b["sha256"]
        })

# ============================================================
# CREATE DATAFRAMES
# ============================================================

columns = [
    "image_1", "image_2",
    "filename_1", "filename_2",
    "split_1", "split_2",
    "class_1", "class_2",
    "phash_distance", "dhash_distance",
    "cross_split", "conflicting_labels",
    "exact_match"
]

near_df = pd.DataFrame(
    near_duplicates,
    columns=columns
)

near_df = near_df.sort_values(
    ["phash_distance", "dhash_distance"]
)

cross_df = near_df[near_df["cross_split"] == True]

conflict_df = near_df[
    near_df["conflicting_labels"] == True
]

aug_df = pd.DataFrame(
    augmented_images,
    columns=["path", "filename", "split", "class"]
)

exact_df = pd.DataFrame(
    exact_duplicates,
    columns=[
        "image_1", "image_2",
        "split_1", "split_2",
        "class_1", "class_2"
    ]
)

# ============================================================
# SAVE REPORTS
# ============================================================

near_df.to_csv(
    OUTPUT_DIR / "near_duplicates.csv",
    index=False
)

cross_df.to_csv(
    OUTPUT_DIR / "cross_split_matches.csv",
    index=False
)

conflict_df.to_csv(
    OUTPUT_DIR / "conflicting_labels.csv",
    index=False
)

aug_df.to_csv(
    OUTPUT_DIR / "augmented_images.csv",
    index=False
)

exact_df.to_csv(
    OUTPUT_DIR / "exact_duplicates.csv",
    index=False
)

pd.DataFrame(
    unreadable_images,
    columns=["path", "error"]
).to_csv(
    OUTPUT_DIR / "unreadable_images.csv",
    index=False
)

# ============================================================
# SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("ADVANCED DUPLICATE ANALYSIS")
print("=" * 60)

print("Total readable images:", total)
print("Exact duplicate pairs:", len(exact_df))
print("Perceptual match pairs:", len(near_df))
print("Cross-split match pairs:", len(cross_df))
print("Potential conflicting-label pairs:", len(conflict_df))

if not near_df.empty:

    unique_images = set(
        near_df["image_1"]
    ) | set(
        near_df["image_2"]
    )

    print("Unique images involved:", len(unique_images))

print("\nAUGMENTED FILENAME ANALYSIS")
print("=" * 60)

print("Total augmented filenames:", len(aug_df))

if not aug_df.empty:

    print(
        aug_df.groupby(
            ["split", "class"]
        ).size()
    )

print("\nCROSS-SPLIT MATCH ANALYSIS")
print("=" * 60)

if not cross_df.empty:

    print(
        cross_df.groupby(
            ["class_1", "class_2"]
        ).size()
    )

    print("\nTop 20 cross-split matches:")

    print(
        cross_df[
            [
                "filename_1",
                "filename_2",
                "class_1",
                "class_2",
                "phash_distance",
                "dhash_distance"
            ]
        ].head(20).to_string(index=False)
    )

else:
    print("No cross-split matches detected.")

# ============================================================
# SIMILARITY DISTRIBUTION
# ============================================================

plt.figure(figsize=(11, 6))

plt.bar(
    range(65),
    distance_distribution,
    color="steelblue"
)

plt.axvline(
    PHASH_THRESHOLD,
    color="red",
    linestyle="--",
    label=f"pHash threshold = {PHASH_THRESHOLD}"
)

plt.yscale("symlog")
plt.xlabel("Perceptual Hash Distance")
plt.ylabel("Number of Image Pairs")
plt.title("BRAINVITA - Image Similarity Distribution")
plt.legend()
plt.grid(alpha=0.2)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "similarity_distribution.png",
    dpi=200
)

plt.close()

# ============================================================
# DUPLICATE CATEGORY COMPARISON
# ============================================================

categories = [
    "Exact\nDuplicates",
    "Perceptual\nMatches",
    "Cross-Split\nMatches",
    "Conflicting\nLabels"
]

counts = [
    len(exact_df),
    len(near_df),
    len(cross_df),
    len(conflict_df)
]

plt.figure(figsize=(10, 6))

bars = plt.bar(
    categories,
    counts,
    color=[
        "steelblue",
        "orange",
        "indianred",
        "mediumpurple"
    ]
)

plt.bar_label(bars, padding=3)
plt.ylabel("Number of Image Pairs")
plt.title("BRAINVITA - Duplicate Audit Summary")
plt.grid(axis="y", alpha=0.2)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "duplicate_summary.png",
    dpi=200
)

plt.close()

# ============================================================
# VISUAL COMPARISON REPORTS
# ============================================================

def create_contact_sheets(df, name):

    if df.empty:
        return

    df = df.head(MAX_VISUAL_PAIRS)

    pairs_per_page = 5

    for start in range(0, len(df), pairs_per_page):

        batch = df.iloc[
            start:start + pairs_per_page
        ]

        fig, axes = plt.subplots(
            len(batch),
            2,
            figsize=(10, 3.5 * len(batch)),
            squeeze=False
        )

        for row, (_, pair) in enumerate(batch.iterrows()):

            with Image.open(pair["image_1"]) as img:
                img1 = ImageOps.exif_transpose(img).convert("L")

            with Image.open(pair["image_2"]) as img:
                img2 = ImageOps.exif_transpose(img).convert("L")

            axes[row, 0].imshow(img1, cmap="gray")
            axes[row, 1].imshow(img2, cmap="gray")

            axes[row, 0].set_title(
                f'{pair["filename_1"]}\n'
                f'{pair["split_1"]}/{pair["class_1"]}'
            )

            axes[row, 1].set_title(
                f'{pair["filename_2"]}\n'
                f'{pair["split_2"]}/{pair["class_2"]}\n'
                f'pHash: {pair["phash_distance"]} | '
                f'dHash: {pair["dhash_distance"]}'
            )

            axes[row, 0].axis("off")
            axes[row, 1].axis("off")

        page = start // pairs_per_page + 1

        fig.suptitle(
            f"BRAINVITA - {name} (Page {page})",
            fontsize=15
        )

        plt.tight_layout()

        plt.savefig(
            CONTACT_DIR / f"{name}_{page}.png",
            dpi=150,
            bbox_inches="tight"
        )

        plt.close()


print("\nGenerating visual comparison reports...")

create_contact_sheets(
    near_df,
    "near_duplicates"
)

create_contact_sheets(
    cross_df,
    "cross_split_matches"
)

create_contact_sheets(
    conflict_df,
    "conflicting_labels"
)

# ============================================================
# COMPLETION
# ============================================================

print("\n" + "=" * 60)
print("ADVANCED DATASET AUDIT COMPLETED")
print("=" * 60)

print("Results saved to:")
print(OUTPUT_DIR.resolve())

print("\nNo dataset images were modified.")
print("Original models remain unchanged.")