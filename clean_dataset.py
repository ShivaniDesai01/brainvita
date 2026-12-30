
from pathlib import Path
from PIL import Image
from collections import Counter
import hashlib
import shutil

# Dataset paths
ROOT = Path(__file__).resolve().parent

SOURCE = ROOT / "dataset"
DESTINATION = ROOT / "cleaned_dataset"

CLASSES = [
    "glioma",
    "meningioma",
    "notumor",
    "pituitary"
]

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

seen_hashes = set()
class_counts = Counter()

total_processed = 0
duplicates_removed = 0
invalid_images = 0


def calculate_hash(file):

    with Image.open(file) as img:

        rgb = img.convert("RGB")

        return hashlib.sha256(
            str(rgb.size).encode()
            + rgb.tobytes()
        ).hexdigest()


# Prevent mixing old and new cleaning results
if DESTINATION.exists():
    raise FileExistsError(
        "cleaned_dataset already exists. "
        "Rename it before running again."
    )


print("BRAINVITA - Dataset Cleaning")
print("=" * 50)

# Testing is processed first to preserve
# the original independent testing images.

for split in ["Testing", "Training"]:

    print(f"\nProcessing {split} dataset...")

    for category in CLASSES:

        source_folder = SOURCE / split / category

        destination_folder = (
            DESTINATION / split / category
        )

        destination_folder.mkdir(
            parents=True,
            exist_ok=True
        )

        files = sorted([
            file for file in source_folder.iterdir()
            if file.is_file()
            and file.suffix.lower() in EXTENSIONS
        ])

        kept = 0
        removed = 0

        for file in files:

            total_processed += 1

            try:
                image_hash = calculate_hash(file)

            except Exception as error:

                invalid_images += 1
                print(f"Invalid image: {file.name}")
                continue

            # Skip previously encountered images
            if image_hash in seen_hashes:

                duplicates_removed += 1
                removed += 1
                continue

            # Copy unique image
            shutil.copy2(
                file,
                destination_folder / file.name
            )

            seen_hashes.add(image_hash)

            kept += 1
            class_counts[(split, category)] += 1

        print(
            f"{category}: "
            f"Kept = {kept}, "
            f"Duplicates skipped = {removed}"
        )


# Calculate final dataset statistics

training_total = sum(
    class_counts[("Training", category)]
    for category in CLASSES
)

testing_total = sum(
    class_counts[("Testing", category)]
    for category in CLASSES
)


print("\n" + "=" * 50)
print("DATASET CLEANING SUMMARY")
print("=" * 50)

print("Original images:", total_processed)
print("Duplicate copies removed:", duplicates_removed)
print("Invalid images skipped:", invalid_images)

print("Cleaned training images:", training_total)
print("Cleaned testing images:", testing_total)

print(
    "Total cleaned images:",
    training_total + testing_total
)

print("\nFinal class distribution:")

for split in ["Training", "Testing"]:

    print(f"\n{split}:")

    for category in CLASSES:

        print(
            f"{category}: "
            f"{class_counts[(split, category)]}"
        )

print("\nCleaned dataset saved to:")
print(DESTINATION)

print("\nOriginal dataset remains unchanged.")
print("Dataset cleaning completed successfully!")
