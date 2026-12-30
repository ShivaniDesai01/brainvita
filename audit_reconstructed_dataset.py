
from pathlib import Path
from itertools import combinations
from collections import defaultdict
import hashlib

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from PIL import Image
import imagehash
from skimage.metrics import structural_similarity


# ==================================================
# 1. CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parent

DATASET = ROOT / "reconstructed_dataset"

REPORTS = ROOT / "results" / "reconstructed_dataset_audit"

MANIFEST = (
    ROOT
    / "results"
    / "dataset_reconstruction"
    / "final_dataset_manifest.csv"
)

REPORTS.mkdir(parents=True, exist_ok=True)

SPLITS = ["Training", "Validation", "Testing"]

CLASSES = [
    "glioma",
    "meningioma",
    "notumor",
    "pituitary"
]

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

PHASH_THRESHOLD = 6
DHASH_THRESHOLD = 6

SSIM_HIGH = 0.95
SSIM_REVIEW = 0.85

IMAGE_SIZE = (256, 256)

print("=" * 60)
print("BRAINVITA - Reconstructed Dataset Audit")
print("=" * 60)


# ==================================================
# 2. READ AND HASH ALL IMAGES
# ==================================================

records = []
unreadable = []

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

            try:

                with Image.open(path) as img:

                    img.load()

                    rgb = img.convert("RGB")
                    gray = img.convert("L")

                    pixels = np.asarray(rgb)

                    pixel_hash = hashlib.sha256(
                        str(pixels.shape).encode()
                        + pixels.tobytes()
                    ).hexdigest()

                    records.append({
                        "path": path.relative_to(
                            ROOT
                        ).as_posix(),

                        "filename": path.name,
                        "split": split,
                        "class": label,

                        "width": img.width,
                        "height": img.height,

                        "sha256": hashlib.sha256(
                            path.read_bytes()
                        ).hexdigest(),

                        "pixel_hash": pixel_hash,

                        "phash": str(
                            imagehash.phash(gray)
                        ),

                        "dhash": str(
                            imagehash.dhash(gray)
                        )
                    })

            except Exception as error:

                unreadable.append({
                    "path": str(path),
                    "error": str(error)
                })


df = pd.DataFrame(records)

df.to_csv(
    REPORTS / "image_inventory.csv",
    index=False
)

pd.DataFrame(
    unreadable,
    columns=["path", "error"]
).to_csv(
    REPORTS / "unreadable_images.csv",
    index=False
)

print("\nTotal readable images:", len(df))
print("Unreadable images:", len(unreadable))


# ==================================================
# 3. MANIFEST VERIFICATION
# ==================================================

print("\n" + "=" * 60)
print("MANIFEST VERIFICATION")
print("=" * 60)

manifest = pd.read_csv(MANIFEST)

expected = set(manifest["destination_path"])
actual = set(df["path"])

missing = expected - actual
unexpected = actual - expected

merged = manifest.merge(
    df,
    left_on="destination_path",
    right_on="path",
    suffixes=("_manifest", "_actual")
)

hash_mismatches = merged[
    merged["sha256_manifest"]
    != merged["sha256_actual"]
]

split_mismatches = merged[
    merged["new_split"] != merged["split"]
]

label_mismatches = merged[
    merged["class_manifest"]
    != merged["class_actual"]
]

group_overlap = merged.groupby(
    "group_id"
)["split"].nunique()

group_overlap = group_overlap[
    group_overlap > 1
]

print("Manifest images:", len(manifest))
print("Physical readable images:", len(df))
print("Missing images:", len(missing))
print("Unexpected images:", len(unexpected))
print("Hash mismatches:", len(hash_mismatches))
print("Split mismatches:", len(split_mismatches))
print("Label mismatches:", len(label_mismatches))
print("Group overlap:", len(group_overlap))


# ==================================================
# 4. EXACT FILE AND PIXEL DUPLICATES
# ==================================================

def duplicate_pairs(column):

    pairs = []

    for _, group in df.groupby(column):

        if len(group) < 2:
            continue

        rows = group.to_dict("records")

        for a, b in combinations(rows, 2):

            pairs.append({
                "image_1": a["path"],
                "image_2": b["path"],

                "split_1": a["split"],
                "split_2": b["split"],

                "class_1": a["class"],
                "class_2": b["class"],

                "cross_split":
                    a["split"] != b["split"],

                "conflicting_labels":
                    a["class"] != b["class"]
            })

    return pd.DataFrame(
        pairs,
        columns=[
            "image_1", "image_2",
            "split_1", "split_2",
            "class_1", "class_2",
            "cross_split",
            "conflicting_labels"
        ]
    )


exact = duplicate_pairs("sha256")
pixel = duplicate_pairs("pixel_hash")

exact.to_csv(
    REPORTS / "exact_duplicates.csv",
    index=False
)

pixel.to_csv(
    REPORTS / "pixel_duplicates.csv",
    index=False
)

exact_cross = exact[
    exact["cross_split"] == True
]

pixel_cross = pixel[
    pixel["cross_split"] == True
]

print("\n" + "=" * 60)
print("EXACT DUPLICATE ANALYSIS")
print("=" * 60)

print("Exact file duplicate pairs:", len(exact))
print("Exact cross-split pairs:", len(exact_cross))

print("Identical pixel pairs:", len(pixel))
print("Cross-split identical pixel pairs:",
      len(pixel_cross))


# ==================================================
# 5. PERCEPTUAL HASH COMPARISON
# ==================================================

print("\nSearching for perceptual matches...")

rows = df.to_dict("records")

phashes = [
    int(row["phash"], 16)
    for row in rows
]

dhashes = [
    int(row["dhash"], 16)
    for row in rows
]

candidates = []

for i in range(len(rows)):

    if i % 500 == 0:

        print(f"Compared {i}/{len(rows)}")

    for j in range(i + 1, len(rows)):

        pdist = (
            phashes[i] ^ phashes[j]
        ).bit_count()

        if pdist > PHASH_THRESHOLD:
            continue

        ddist = (
            dhashes[i] ^ dhashes[j]
        ).bit_count()

        if ddist > DHASH_THRESHOLD:
            continue

        a = rows[i]
        b = rows[j]

        candidates.append({
            "image_1": a["path"],
            "image_2": b["path"],

            "split_1": a["split"],
            "split_2": b["split"],

            "class_1": a["class"],
            "class_2": b["class"],

            "phash_distance": pdist,
            "dhash_distance": ddist,

            "cross_split":
                a["split"] != b["split"],

            "conflicting_labels":
                a["class"] != b["class"]
        })


columns = [
    "image_1", "image_2",
    "split_1", "split_2",
    "class_1", "class_2",
    "phash_distance", "dhash_distance",
    "cross_split", "conflicting_labels"
]

near = pd.DataFrame(
    candidates,
    columns=columns
)

near.to_csv(
    REPORTS / "perceptual_matches.csv",
    index=False
)

cross = near[
    near["cross_split"] == True
].copy()

conflict = near[
    near["conflicting_labels"] == True
].copy()

print("\nTotal perceptual pairs:", len(near))
print("Cross-split candidate pairs:", len(cross))
print("Conflicting-label candidates:", len(conflict))


# ==================================================
# 6. SSIM VERIFICATION
# ==================================================

print("\nVerifying cross-split and label conflicts...")

review = near[
    (near["cross_split"] == True)
    | (near["conflicting_labels"] == True)
].copy()


def load_gray(path):

    with Image.open(ROOT / path) as img:

        return np.asarray(
            img.convert("L").resize(
                IMAGE_SIZE,
                Image.Resampling.BILINEAR
            )
        )


scores = []
statuses = []

for index, row in enumerate(
    review.itertuples(index=False)
):

    a = load_gray(row.image_1)
    b = load_gray(row.image_2)

    score = structural_similarity(
        a,
        b,
        data_range=255
    )

    scores.append(score)

    if score >= SSIM_HIGH:

        statuses.append("high_similarity")

    elif score >= SSIM_REVIEW:

        statuses.append("manual_review")

    else:

        statuses.append("low_ssim")

    if (index + 1) % 100 == 0:

        print(
            f"Verified {index + 1}/{len(review)}"
        )


review["ssim"] = scores
review["status"] = statuses

review.to_csv(
    REPORTS / "ssim_verification.csv",
    index=False
)

cross_verified = review[
    review["cross_split"] == True
]

high_cross = cross_verified[
    cross_verified["status"] == "high_similarity"
]

manual_cross = cross_verified[
    cross_verified["status"] == "manual_review"
]

high_conflicts = review[
    (review["conflicting_labels"] == True)
    & (review["status"] == "high_similarity")
]

cross_verified.to_csv(
    REPORTS / "cross_split_matches.csv",
    index=False
)

high_cross.to_csv(
    REPORTS / "high_similarity_cross_split.csv",
    index=False
)

high_conflicts.to_csv(
    REPORTS / "high_similarity_conflicts.csv",
    index=False
)


# ==================================================
# 7. PARTITION-WISE LEAKAGE SUMMARY
# ==================================================

print("\n" + "=" * 60)
print("PARTITION-WISE LEAKAGE ANALYSIS")
print("=" * 60)

summary = []

for split_a, split_b in combinations(SPLITS, 2):

    matches = cross_verified[
        (
            (cross_verified["split_1"] == split_a)
            & (cross_verified["split_2"] == split_b)
        )
        |
        (
            (cross_verified["split_1"] == split_b)
            & (cross_verified["split_2"] == split_a)
        )
    ]

    high = matches[
        matches["status"] == "high_similarity"
    ]

    manual = matches[
        matches["status"] == "manual_review"
    ]

    summary.append({
        "partition_1": split_a,
        "partition_2": split_b,
        "candidate_pairs": len(matches),
        "high_similarity": len(high),
        "manual_review": len(manual)
    })


summary = pd.DataFrame(summary)

print(summary.to_string(index=False))

summary.to_csv(
    REPORTS / "partition_leakage_summary.csv",
    index=False
)


# ==================================================
# 8. VISUAL REPORT
# ==================================================

labels = [
    "Exact file\ncross-split",
    "Identical pixel\ncross-split",
    "Perceptual\ncross-split",
    "High SSIM\ncross-split",
    "Manual review\ncross-split"
]

values = [
    len(exact_cross),
    len(pixel_cross),
    len(cross),
    len(high_cross),
    len(manual_cross)
]

plt.figure(figsize=(11, 6))

bars = plt.bar(
    labels,
    values,
    color=[
        "steelblue",
        "teal",
        "orange",
        "indianred",
        "mediumpurple"
    ]
)

for bar, value in zip(bars, values):

    plt.text(
        bar.get_x() + bar.get_width() / 2,
        value,
        str(value),
        ha="center",
        va="bottom"
    )

plt.title(
    "BRAINVITA - Post-Reconstruction Leakage Audit"
)

plt.ylabel("Number of image pairs")

plt.ylim(0, max(values + [1]) * 1.2)

plt.tight_layout()

plt.savefig(
    REPORTS / "leakage_summary.png",
    dpi=200
)

plt.close()


# ==================================================
# 9. FINAL REPORT
# ==================================================

integrity_ok = (
    len(df) == len(manifest)
    and not manifest["destination_path"].duplicated().any()
    and len(unreadable) == 0
    and len(missing) == 0
    and len(unexpected) == 0
    and len(hash_mismatches) == 0
    and len(split_mismatches) == 0
    and len(label_mismatches) == 0
    and len(group_overlap) == 0
)

print("\n" + "=" * 60)
print("FINAL AUDIT SUMMARY")
print("=" * 60)

print("Readable images:", len(df))
print("Unreadable images:", len(unreadable))

print("Manifest integrity:",
      "PASS" if integrity_ok else "FAIL")

print("Exact file duplicates:", len(exact))
print("Exact cross-split pairs:", len(exact_cross))

print("Identical pixel pairs:", len(pixel))
print("Cross-split identical pixels:", len(pixel_cross))

print("Perceptual candidate pairs:", len(near))
print("Cross-split candidates:", len(cross))

print("High-similarity cross-split pairs:",
      len(high_cross))

print("Manual-review cross-split pairs:",
      len(manual_cross))

print("Conflicting-label candidates:",
      len(conflict))

print("High-similarity conflicting labels:",
      len(high_conflicts))

if (
    integrity_ok
    and len(exact_cross) == 0
    and len(pixel_cross) == 0
    and len(high_cross) == 0
    and len(manual_cross) == 0
    and len(high_conflicts) == 0
):

    print("\nAUDIT STATUS: PRELIMINARY PASS")

else:

    print("\nAUDIT STATUS: REVIEW REQUIRED")

print("\nReports saved to:")
print(REPORTS)

print("\nNo dataset images were modified.")
print("No model files were modified.")
