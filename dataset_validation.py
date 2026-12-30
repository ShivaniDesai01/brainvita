
from pathlib import Path
from PIL import Image
from collections import defaultdict, Counter
import hashlib

DATASET = Path(__file__).resolve().parent / "cleaned_dataset"

CLASSES = [
    "glioma",
    "meningioma",
    "notumor",
    "pituitary"
]

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

corrupted = []
image_hashes = defaultdict(list)
dimensions = Counter()
formats = Counter()
class_counts = Counter()

total_images = 0
valid_images = 0

print("BRAINVITA - Dataset Quality Verification")
print("=" * 55)

for split in ["Training", "Testing"]:

    print(f"\nChecking {split} dataset...")

    for category in CLASSES:

        folder = DATASET / split / category

        if not folder.is_dir():
            raise FileNotFoundError(folder)

        files = [
            f for f in folder.iterdir()
            if f.is_file()
            and f.suffix.lower() in EXTENSIONS
        ]

        valid_count = 0

        for file in files:

            total_images += 1

            try:
                # Verify image integrity
                with Image.open(file) as img:
                    img.verify()

                # Decode image and calculate pixel hash
                with Image.open(file) as img:

                    rgb = img.convert("RGB")

                    hash_value = hashlib.sha256(
                        str(rgb.size).encode()
                        + rgb.tobytes()
                    ).hexdigest()

                    dimensions[img.size] += 1
                    formats[img.format] += 1

                image_hashes[hash_value].append(
                    (split, category, str(file))
                )

                valid_count += 1
                valid_images += 1

            except Exception as e:
                corrupted.append((str(file), str(e)))

        class_counts[(split, category)] = valid_count

        print(
            f"{category}: "
            f"{valid_count}/{len(files)} valid images"
        )

# Identify duplicate images
duplicates = {
    h: files
    for h, files in image_hashes.items()
    if len(files) > 1
}

# Identify training-testing data leakage
leakage = []

# Identify conflicting class labels
conflicts = []

for files in duplicates.values():

    splits = {item[0] for item in files}
    labels = {item[1] for item in files}

    if len(splits) > 1:
        leakage.append(files)

    if len(labels) > 1:
        conflicts.append(files)

# Display summary
print("\n" + "=" * 55)
print("DATASET QUALITY REPORT")
print("=" * 55)

print("Total images:", total_images)
print("Valid images:", valid_images)
print("Corrupted images:", len(corrupted))
print("Unique image hashes:", len(image_hashes))
print("Duplicate image groups:", len(duplicates))

print(
    "Training-testing leakage groups:",
    len(leakage)
)

print(
    "Conflicting label groups:",
    len(conflicts)
)

print("\nImage formats:")

for fmt, count in formats.items():
    print(f"{fmt}: {count}")

print("\nMost common image dimensions:")

for size, count in dimensions.most_common(10):
    print(f"{size}: {count} images")

print("\nClass distribution:")

for split in ["Training", "Testing"]:

    print(f"\n{split}:")

    for category in CLASSES:
        print(
            f"{category}: "
            f"{class_counts[(split, category)]}"
        )

# Save detailed report
report_path = Path(__file__).resolve().parent / \
    "dataset_quality_report.txt"

with open(report_path, "w", encoding="utf-8") as report:

    report.write("BRAINVITA DATASET QUALITY REPORT\n")

    report.write(f"\nTotal images: {total_images}\n")
    report.write(f"Valid images: {valid_images}\n")
    report.write(f"Corrupted images: {len(corrupted)}\n")
    report.write(f"Duplicate groups: {len(duplicates)}\n")
    report.write(f"Leakage groups: {len(leakage)}\n")
    report.write(f"Label conflicts: {len(conflicts)}\n")

    report.write("\nCORRUPTED IMAGES\n")

    for file, error in corrupted:
        report.write(f"{file}: {error}\n")

    report.write("\nDUPLICATE IMAGE GROUPS\n")

    for i, files in enumerate(duplicates.values(), 1):

        report.write(f"\nGroup {i}\n")

        for item in files:
            report.write(str(item) + "\n")

    report.write("\nTRAINING-TESTING LEAKAGE\n")

    for files in leakage:

        report.write("\nLeakage group:\n")

        for item in files:
            report.write(str(item) + "\n")

    report.write("\nCONFLICTING LABELS\n")

    for files in conflicts:

        report.write("\nConflict group:\n")

        for item in files:
            report.write(str(item) + "\n")

print("\nDetailed report saved to:")
print(report_path)

print("\nDataset verification completed!")
