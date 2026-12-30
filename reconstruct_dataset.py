
from pathlib import Path
from functools import lru_cache
import hashlib

import numpy as np
import pandas as pd
from PIL import Image
from skimage.metrics import structural_similarity

# ==================================================
# 1. CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parent

ORIGINAL = ROOT / "dataset"
CLEANED = ROOT / "cleaned_dataset"

AUDIT = ROOT / "results" / "advanced_dataset_audit"
OUTPUT = ROOT / "results" / "dataset_reconstruction"

OUTPUT.mkdir(parents=True, exist_ok=True)

CLASSES = [
    "glioma",
    "meningioma",
    "notumor",
    "pituitary"
]

SPLITS = ["Training", "Testing"]

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

IMAGE_SIZE = (256, 256)

# Preliminary thresholds, subject to verification
HIGH_SSIM = 0.95
REVIEW_SSIM = 0.85

print("=" * 60)
print("BRAINVITA - Dataset Reconstruction Planning")
print("=" * 60)


# ==================================================
# 2. INVENTORY
# ==================================================

def inventory(directory):

    records = {}

    for split in SPLITS:
        for label in CLASSES:

            folder = directory / split / label

            if not folder.is_dir():
                raise FileNotFoundError(folder)

            for path in sorted(folder.iterdir()):

                if path.suffix.lower() not in EXTENSIONS:
                    continue

                if not path.is_file():
                    continue

                key = path.relative_to(
                    directory
                ).as_posix()

                records[key] = path

    return records


original_files = inventory(ORIGINAL)
cleaned_files = inventory(CLEANED)

print("\nOriginal images:", len(original_files))
print("Cleaned images:", len(cleaned_files))

common = set(original_files) & set(cleaned_files)

removed = set(original_files) - set(cleaned_files)

unmapped = set(cleaned_files) - set(original_files)

print("Matching relative paths:", len(common))
print("Previously removed images:", len(removed))
print("Unmapped cleaned images:", len(unmapped))


# ==================================================
# 3. VERIFY FILE CORRESPONDENCE
# ==================================================

def file_hash(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def pixel_hash(path):

    with Image.open(path) as image:

        image = image.convert("RGB")

        dimensions = str(image.size).encode()

        return hashlib.sha256(
            dimensions + image.tobytes()
        ).hexdigest()


mapping_records = []

for index, key in enumerate(sorted(common)):

    original_path = original_files[key]
    cleaned_path = cleaned_files[key]

    same_file = (
        file_hash(original_path)
        == file_hash(cleaned_path)
    )

    same_pixels = same_file or (
        pixel_hash(original_path)
        == pixel_hash(cleaned_path)
    )

    mapping_records.append({
        "relative_path": key,
        "original_path": str(original_path),
        "cleaned_path": str(cleaned_path),
        "same_file": same_file,
        "same_pixels": same_pixels
    })

    if (index + 1) % 1000 == 0:
        print(
            f"Verified {index + 1}/{len(common)}"
        )


mapping = pd.DataFrame(mapping_records)

mapping.to_csv(
    OUTPUT / "image_mapping.csv",
    index=False
)

pd.DataFrame({
    "relative_path": sorted(removed)
}).to_csv(
    OUTPUT / "previously_removed.csv",
    index=False
)

pd.DataFrame({
    "relative_path": sorted(unmapped)
}).to_csv(
    OUTPUT / "unmapped_images.csv",
    index=False
)

if mapping.empty:
    raise RuntimeError("No matching images found.")

print("\nFILE CORRESPONDENCE")
print("=" * 60)

print(
    "Identical files:",
    int(mapping["same_file"].sum())
)

print(
    "Identical decoded pixels:",
    int(mapping["same_pixels"].sum())
)

print(
    "Changed pixel content:",
    int((~mapping["same_pixels"]).sum())
)

if unmapped or not mapping["same_pixels"].all():

    raise RuntimeError(
        "Dataset correspondence requires review. "
        "Inspect image_mapping.csv before proceeding."
    )


# ==================================================
# 4. LOAD ADVANCED AUDIT RESULTS
# ==================================================

near = pd.read_csv(
    AUDIT / "near_duplicates.csv"
)

exact = pd.read_csv(
    AUDIT / "exact_duplicates.csv"
)

augmented = pd.read_csv(
    AUDIT / "augmented_images.csv"
)


def relative_key(path):

    path = Path(path)

    if not path.is_absolute():
        path = ROOT / path

    return path.resolve().relative_to(
        ORIGINAL.resolve()
    ).as_posix()


# ==================================================
# 5. SSIM VERIFICATION
# ==================================================

@lru_cache(maxsize=256)
def load_image(key):

    with Image.open(original_files[key]) as image:

        image = image.convert("L")

        image = image.resize(
            IMAGE_SIZE,
            Image.Resampling.LANCZOS
        )

        return np.asarray(
            image,
            dtype=np.uint8
        )


def calculate_ssim(key1, key2):

    image1 = load_image(key1)
    image2 = load_image(key2)

    return float(
        structural_similarity(
            image1,
            image2,
            data_range=255
        )
    )


records = []

print("\nVERIFYING PERCEPTUAL MATCHES")
print("=" * 60)

for index, row in enumerate(
    near.itertuples(index=False)
):

    key1 = relative_key(row.image_1)
    key2 = relative_key(row.image_2)

    score = calculate_ssim(key1, key2)

    if score >= HIGH_SSIM:
        status = "high_similarity"

    elif score >= REVIEW_SSIM:
        status = "manual_review"

    else:
        status = "low_ssim"

    records.append({
        "image_1": key1,
        "image_2": key2,
        "class_1": row.class_1,
        "class_2": row.class_2,
        "split_1": row.split_1,
        "split_2": row.split_2,
        "phash_distance": row.phash_distance,
        "dhash_distance": row.dhash_distance,
        "ssim": score,
        "status": status,
        "both_in_cleaned": (
            key1 in cleaned_files
            and key2 in cleaned_files
        ),
        "cross_split": (
            row.split_1 != row.split_2
        ),
        "conflicting_labels": (
            row.class_1 != row.class_2
        )
    })

    if (index + 1) % 500 == 0:

        print(
            f"Compared {index + 1}/{len(near)}"
        )


verified = pd.DataFrame(records)

verified.to_csv(
    OUTPUT / "ssim_verification.csv",
    index=False
)

active = verified[
    verified["both_in_cleaned"]
].copy()

active.to_csv(
    OUTPUT / "cleaned_dataset_matches.csv",
    index=False
)

cross = active[
    active["cross_split"]
].copy()

cross.to_csv(
    OUTPUT / "cleaned_cross_split_matches.csv",
    index=False
)

conflicts = verified[
    verified["conflicting_labels"]
].copy()

conflicts.to_csv(
    OUTPUT / "conflicting_label_review.csv",
    index=False
)


# ==================================================
# 6. CONSTRUCT CANDIDATE DUPLICATE GROUPS
# ==================================================

parent = {
    key: key
    for key in original_files
}


def find(key):

    while parent[key] != key:

        parent[key] = parent[parent[key]]
        key = parent[key]

    return key


def union(key1, key2):

    root1 = find(key1)
    root2 = find(key2)

    if root1 != root2:
        parent[root2] = root1


# Exact duplicates are always grouped.

for row in exact.itertuples(index=False):

    union(
        relative_key(row.image_1),
        relative_key(row.image_2)
    )


# Conservatively group all perceptual candidates.
# Low SSIM does not prove that images are unrelated.
# This does NOT mean all candidates are duplicates.

for row in verified.itertuples(index=False):

    union(row.image_1, row.image_2)


groups = {}

for key in sorted(original_files):

    root = find(key)

    groups.setdefault(root, []).append(key)


# ==================================================
# 7. BUILD RECONSTRUCTION MANIFEST
# ==================================================

augmented_keys = {
    relative_key(path)
    for path in augmented["path"]
}

manifest_records = []
group_records = []

for index, members in enumerate(
    groups.values(), start=1
):

    group_id = f"G{index:05d}"

    labels = {
        Path(key).parts[1]
        for key in members
    }

    original_splits = {
        Path(key).parts[0]
        for key in members
    }

    conflicting = len(labels) > 1

    group_records.append({
        "group_id": group_id,
        "total_members": len(members),
        "cleaned_members": sum(
            key in cleaned_files
            for key in members
        ),
        "labels": "|".join(sorted(labels)),
        "cross_split": len(original_splits) > 1,
        "conflicting_labels": conflicting
    })

    for key in members:

        split, label, filename = Path(key).parts

        if key not in cleaned_files:
            action = "previously_removed"

        elif conflicting:
            action = "quarantine_candidate"

        elif key in augmented_keys:
            action = "exclude_augmented"

        else:
            action = "eligible"

        manifest_records.append({
            "group_id": group_id,
            "relative_path": key,
            "filename": filename,
            "original_split": split,
            "class": label,
            "group_size": len(members),
            "action": action
        })


manifest = pd.DataFrame(manifest_records)

group_summary = pd.DataFrame(group_records)

manifest.to_csv(
    OUTPUT / "reconstruction_manifest.csv",
    index=False
)

group_summary.to_csv(
    OUTPUT / "duplicate_groups.csv",
    index=False
)


# ==================================================
# 8. FINAL REPORT
# ==================================================

print("\n" + "=" * 60)
print("SSIM VERIFICATION SUMMARY")
print("=" * 60)

print(verified["status"].value_counts())

print("\nCLEANED DATASET MATCHES")

print("Candidate pairs:", len(active))

print("Cross-split pairs:", len(cross))

print(
    "High-similarity cross-split pairs:",
    int((cross["ssim"] >= HIGH_SSIM).sum())
)

test_candidates = set()

for row in cross.itertuples(index=False):

    if row.split_1 == "Testing":
        test_candidates.add(row.image_1)

    if row.split_2 == "Testing":
        test_candidates.add(row.image_2)

test_count = sum(
    key.startswith("Testing/")
    for key in cleaned_files
)

print(
    "Unique testing candidates:",
    len(test_candidates)
)

if test_count:

    print(
        "Testing candidate percentage:",
        round(
            100 * len(test_candidates) / test_count,
            2
        )
    )


print("\nDUPLICATE GROUP ANALYSIS")

print("Total groups:", len(groups))

print(
    "Multi-image candidate groups:",
    int(
        (group_summary["total_members"] > 1).sum()
    )
)

print(
    "Largest group:",
    group_summary["total_members"].max()
)

print(
    "Conflicting-label candidate groups:",
    int(
        group_summary["conflicting_labels"].sum()
    )
)

print("\nRECONSTRUCTION PLAN")

print(
    pd.crosstab(
        manifest["class"],
        manifest["action"]
    ).to_string()
)

eligible = manifest[
    manifest["action"] == "eligible"
]

print("\nEligible images by class:")

print(eligible["class"].value_counts())

print("\nTotal eligible images:", len(eligible))

print(
    "Eligible groups:",
    eligible["group_id"].nunique()
)

print("\nLargest candidate groups:")

print(
    group_summary.nlargest(
        10, "total_members"
    ).to_string(index=False)
)

print("\n" + "=" * 60)
print("RECONSTRUCTION PLANNING COMPLETED")
print("=" * 60)

print("\nReports saved to:")
print(OUTPUT)

print("\nNo dataset images were modified.")
print("No model files were modified.")
print("No new dataset has been created yet.")
