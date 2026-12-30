
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

DATASET = Path(__file__).resolve().parent / "dataset"

classes = [
    "glioma",
    "meningioma",
    "notumor",
    "pituitary"
]

extensions = {".jpg", ".jpeg", ".png", ".bmp"}

data = []

for split in ["Training", "Testing"]:

    print(f"\n{split} Dataset")
    print("-" * 35)

    for category in classes:

        folder = DATASET / split / category

        if not folder.is_dir():
            raise FileNotFoundError(folder)

        images = [
            file for file in folder.iterdir()
            if file.is_file()
            and file.suffix.lower() in extensions
        ]

        print(f"{category}: {len(images)} images")

        data.append({
            "Dataset": split,
            "Class": category,
            "Images": len(images)
        })

df = pd.DataFrame(data)

print("\nDataset Summary:")
print(df.to_string(index=False))

print("\nTotal Training Images:",
      df[df["Dataset"] == "Training"]["Images"].sum())

print("Total Testing Images:",
      df[df["Dataset"] == "Testing"]["Images"].sum())

print("Total Images:", df["Images"].sum())

# Plot class distribution

distribution = df.pivot(
    index="Class",
    columns="Dataset",
    values="Images"
)

distribution.plot(
    kind="bar",
    figsize=(10, 6),
    color=["#969FF5", "#91C65B"]
)

plt.title("BRAINVITA - Dataset Distribution")
plt.xlabel("Tumor Category")
plt.ylabel("Number of Images")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("results/class_distribution.png",
            dpi=300, bbox_inches="tight")
plt.close()

# Display sample MRI images

fig, axes = plt.subplots(1, 4, figsize=(14, 4))

for i, category in enumerate(classes):

    folder = DATASET / "Training" / category

    images = sorted([
        file for file in folder.iterdir()
        if file.is_file()
        and file.suffix.lower() in extensions
    ])

    if images:
        with Image.open(images[0]) as img:
            axes[i].imshow(img.convert("L"), cmap="gray")
            print(f"{category} sample dimensions: {img.size}")

    axes[i].set_title(category.capitalize())
    axes[i].axis("off")

plt.suptitle("BRAINVITA - Sample MRI Images")
plt.tight_layout()
plt.savefig("results/sample_images.png",
            dpi=300, bbox_inches="tight")
plt.close()
