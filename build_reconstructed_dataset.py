
from pathlib import Path
import hashlib
import shutil
import random

import pandas as pd

# ==================================================
# 1. CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parent

SOURCE = ROOT / "cleaned_dataset"
DESTINATION = ROOT / "reconstructed_dataset"

REPORTS = ROOT / "results" / "dataset_reconstruction"

MANIFEST = REPORTS / "reconstruction_manifest.csv"

CLASSES = [
    "glioma",
    "meningioma",
    "notumor",
    "pituitary"
]

RATIOS = {
    "Training": 0.70,
    "Validation": 0.15,
    "Testing": 0.15
}

SEED = 42
rng = random.Random(SEED)

print("=" * 60)
print("BRAINVITA - Group-Aware Dataset Reconstruction")
print("=" * 60)

if DESTINATION.exists():
    raise FileExistsError(
        "reconstructed_dataset already exists. "
        "No files have been overwritten."
    )


# ==================================================
# 2. LOAD RECONSTRUCTION MANIFEST
# ==================================================

manifest = pd.read_csv(MANIFEST)

eligible = manifest[
    manifest["action"] == "eligible"
].copy()

print("\nEligible images:", len(eligible))

print(
    "Eligible groups:",
    eligible["group_id"].nunique()
)

if eligible["relative_path"].duplicated().any():
    raise ValueError("Duplicate manifest paths.")

for path in eligible["relative_path"]:

    if not (SOURCE / path).is_file():
        raise FileNotFoundError(SOURCE / path)

group_classes = eligible.groupby(
    "group_id"
)["class"].nunique()

if (group_classes > 1).any():
    raise ValueError(
        "Conflicting-label eligible group detected."
    )


# ==================================================
# 3. REMOVE EXACT DUPLICATE FILES
# ==================================================

print("\nChecking exact duplicate files...")

seen = {}
retained = []
excluded = []

for row in eligible.sort_values(
    "relative_path"
).to_dict("records"):

    path = SOURCE / row["relative_path"]

    digest = hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

    row["sha256"] = digest

    if digest in seen:

        previous = seen[digest]

        if previous["class"] != row["class"]:
            raise ValueError(
                "Exact duplicate with conflicting labels."
            )

        if previous["group_id"] != row["group_id"]:
            raise ValueError(
                "Exact duplicate across different groups."
            )

        row["retained_image"] = previous[
            "relative_path"
        ]

        excluded.append(row)

    else:

        seen[digest] = row
        retained.append(row)

eligible = pd.DataFrame(retained)

pd.DataFrame(
    excluded,
    columns=list(eligible.columns) + [
        "retained_image"
    ]
).to_csv(
    REPORTS / "additional_exact_duplicates.csv",
    index=False
)

print("Additional exact duplicates:", len(excluded))
print("Remaining images:", len(eligible))


# ==================================================
# 4. GROUP-AWARE STRATIFIED SPLITTING
# ==================================================

allocations = {}

for label in CLASSES:

    class_data = eligible[
        eligible["class"] == label
    ]

    groups = list(
        class_data.groupby("group_id").size().items()
    )

    if len(groups) < 3:
        raise ValueError(
            f"Insufficient groups for {label}"
        )

    rng.shuffle(groups)

    # Allocate larger groups first.
    groups.sort(
        key=lambda item: item[1],
        reverse=True
    )

    total = len(class_data)

    targets = {
        split: total * ratio
        for split, ratio in RATIOS.items()
    }

    counts = {
        split: 0
        for split in RATIOS
    }

    for group_id, size in groups:

        # Assign to the partition with the
        # largest remaining image deficit.
        selected = max(
            RATIOS,
            key=lambda split: (
                targets[split] - counts[split]
            )
        )

        allocations[group_id] = selected
        counts[selected] += size

    print(f"\n{label.upper()}")

    for split in RATIOS:

        print(
            f"{split:12s}: {counts[split]:4d} "
            f"(target: {targets[split]:.1f})"
        )


eligible["new_split"] = eligible[
    "group_id"
].map(allocations)

if eligible["new_split"].isna().any():
    raise ValueError("Unassigned images detected.")


# ==================================================
# 5. VERIFY PARTITION INDEPENDENCE
# ==================================================

print("\nVerifying group independence...")

group_overlap = eligible.groupby(
    "group_id"
)["new_split"].nunique()

if (group_overlap > 1).any():
    raise ValueError(
        "Candidate group crosses partitions."
    )

hash_overlap = eligible.groupby(
    "sha256"
)["new_split"].nunique()

if (hash_overlap > 1).any():
    raise ValueError(
        "Exact duplicate crosses partitions."
    )

summary = pd.crosstab(
    eligible["class"],
    eligible["new_split"]
).reindex(
    index=CLASSES,
    columns=list(RATIOS),
    fill_value=0
)

if (summary == 0).any().any():
    raise ValueError(
        "A class is missing from a partition."
    )

print("Group overlap: 0")
print("Exact file hash overlap: 0")


# ==================================================
# 6. PREPARE DESTINATION PATHS
# ==================================================

destination_paths = []

for row in eligible.itertuples(index=False):

    # Prefix with the original split to
    # prevent filename collisions.

    filename = (
        f"{row.original_split}_"
        f"{row.filename}"
    )

    destination = (
        DESTINATION
        / row.new_split
        / getattr(row, "_5", "")
    )

    # Obtain class through the original path.
    label = Path(row.relative_path).parts[1]

    destination = (
        DESTINATION
        / row.new_split
        / label
        / filename
    )

    destination_paths.append(
        destination.relative_to(ROOT).as_posix()
    )

eligible["destination_path"] = destination_paths

if eligible["destination_path"].duplicated().any():
    raise ValueError(
        "Destination filename collision detected."
    )


# ==================================================
# 7. CREATE NEW DATASET
# ==================================================

print("\nCreating reconstructed dataset...")

DESTINATION.mkdir(exist_ok=False)

for split in RATIOS:

    for label in CLASSES:

        (DESTINATION / split / label).mkdir(
            parents=True,
            exist_ok=False
        )

for index, row in enumerate(
    eligible.itertuples(index=False)
):

    source = SOURCE / row.relative_path
    destination = ROOT / row.destination_path

    if destination.exists():
        raise FileExistsError(destination)

    shutil.copy2(source, destination)

    if (index + 1) % 500 == 0:

        print(
            f"Copied {index + 1}/{len(eligible)}"
        )


# ==================================================
# 8. VERIFY COPIED FILES
# ==================================================

print("\nVerifying reconstructed files...")

for row in eligible.itertuples(index=False):

    path = ROOT / row.destination_path

    digest = hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

    if digest != row.sha256:

        raise ValueError(
            f"Copied file verification failed: {path}"
        )

print("All copied files verified successfully.")


# ==================================================
# 9. SAVE FINAL MANIFEST
# ==================================================

eligible.to_csv(
    REPORTS / "final_dataset_manifest.csv",
    index=False
)

summary["Total"] = summary.sum(axis=1)

summary.loc["Total"] = summary.sum(axis=0)

summary.to_csv(
    REPORTS / "reconstructed_dataset_summary.csv"
)

group_summary = eligible.groupby(
    ["new_split", "class"]
)["group_id"].nunique()

group_summary.to_csv(
    REPORTS / "reconstructed_group_summary.csv"
)


# ==================================================
# 10. FINAL REPORT
# ==================================================

print("\n" + "=" * 60)
print("RECONSTRUCTED DATASET SUMMARY")
print("=" * 60)

print(summary.to_string())

print("\nGroups by partition:")

print(
    eligible.groupby(
        "new_split"
    )["group_id"].nunique()
)

print("\nActual partition percentages:")

print(
    (
        eligible["new_split"]
        .value_counts(normalize=True) * 100
    ).round(2)
)

print("\nTotal reconstructed images:", len(eligible))

print(
    "Total reconstructed groups:",
    eligible["group_id"].nunique()
)

print("\nCross-partition group overlap: 0")
print("Cross-partition exact hash overlap: 0")

print("\n" + "=" * 60)
print("DATASET RECONSTRUCTION COMPLETED")
print("=" * 60)

print("\nDataset saved to:")
print(DESTINATION)

print("\nOriginal dataset remains unchanged.")
print("Previously cleaned dataset remains unchanged.")
print("Existing model files remain unchanged.")
