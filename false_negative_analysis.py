
from gradcam import (
    load_model,
    build_gradcam_model,
    preprocess_image,
    make_prediction,
    analyze_image,
    display_results,
    DATASET,
    ROOT,
    CLASSES,
    EXTENSIONS,
    THRESHOLD
)

import gradcam
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ==========================================
# 1. CONFIGURATION
# ==========================================

RESULTS = ROOT / "results" / "false_negatives"
RESULTS.mkdir(parents=True, exist_ok=True)

# Redirect Grad-CAM output to this folder

gradcam.RESULTS = RESULTS

BATCH_SIZE = 16

print("\nBRAINVITA - False Negative Analysis")
print("=" * 60)

model = load_model()
grad_model = build_gradcam_model(model)

print("Model loaded successfully!")
print("Threshold:", THRESHOLD)

records = []

# ==========================================
# 2. IDENTIFY FALSE NEGATIVES
# ==========================================

for category in CLASSES:

    if category == "notumor":
        continue

    folder = DATASET / category

    files = sorted([
        file for file in folder.iterdir()
        if file.is_file()
        and file.suffix.lower() in EXTENSIONS
    ])

    missed = 0

    print("\nAnalyzing:", category)

    for start in range(0, len(files), BATCH_SIZE):

        batch_files = files[
            start:start + BATCH_SIZE
        ]

        images = []

        for path in batch_files:

            _, image_batch = preprocess_image(path)

            images.append(
                image_batch[0].numpy()
            )

        predictions = model(
            np.stack(images),
            training=False
        ).numpy()

        for path, probabilities in zip(
            batch_files, predictions
        ):

            predicted_index, tumor_score = (
                make_prediction(probabilities)
            )

            predicted_class = CLASSES[
                predicted_index
            ]

            if predicted_class == "notumor":

                missed += 1

                record = {
                    "image": path.name,
                    "image_path": str(path),
                    "actual_class": category,
                    "predicted_class": predicted_class,
                    "tumor_score": tumor_score,
                    "threshold": THRESHOLD
                }

                for i, name in enumerate(CLASSES):

                    record[f"{name}_score"] = float(
                        probabilities[i]
                    )

                records.append(record)

    print("Total images:", len(files))
    print("False negatives:", missed)

# ==========================================
# 3. SAVE FALSE NEGATIVE REPORT
# ==========================================

df = pd.DataFrame(records)

if df.empty:

    print("\nNo false negatives found.")
    raise SystemExit

df = df.sort_values(
    "tumor_score",
    ascending=True
)

df.to_csv(
    RESULTS / "false_negative_report.csv",
    index=False
)

print("\n" + "=" * 60)
print("FALSE NEGATIVE SUMMARY")
print("=" * 60)

print("Total false negatives:", len(df))

print("\nClass-wise distribution:")

print(df["actual_class"].value_counts())

print("\nTumor score statistics:")

print(df["tumor_score"].describe())

# ==========================================
# 4. SELECT REPRESENTATIVE FAILURE CASES
# ==========================================

selected = []

for category in CLASSES:

    subset = df[
        df["actual_class"] == category
    ].sort_values("tumor_score")

    if subset.empty:
        continue

    # Lowest, median and highest tumor scores

    positions = sorted(set([
        0,
        len(subset) // 2,
        len(subset) - 1
    ]))

    for position in positions:

        selected.append(
            subset.iloc[position]
        )

# ==========================================
# 5. GENERATE GRAD-CAM FOR FAILURE CASES
# ==========================================

for record in selected:

    result = analyze_image(
        model,
        grad_model,
        record["image_path"]
    )

    display_results(
        result,
        record["actual_class"],
        record["image_path"]
    )

# ==========================================
# 6. TUMOR SCORE DISTRIBUTION
# ==========================================

plt.figure(figsize=(10, 6))

for category in CLASSES:

    subset = df[
        df["actual_class"] == category
    ]

    if not subset.empty:

        plt.hist(
            subset["tumor_score"],
            bins=np.linspace(0, 1, 21),
            alpha=0.6,
            label=category.capitalize()
        )

plt.axvline(
    THRESHOLD,
    color="red",
    linestyle="--",
    label=f"Threshold = {THRESHOLD:.2f}"
)

plt.title(
    "BRAINVITA - False Negative Score Distribution"
)

plt.xlabel("Combined Tumor Score")
plt.ylabel("Number of Images")
plt.xlim(0, 1)
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    RESULTS / "false_negative_distribution.png",
    dpi=300
)

print("\n" + "=" * 60)
print("FALSE NEGATIVE ANALYSIS COMPLETED")
print("=" * 60)

print("Total false negatives:", len(df))
print("Grad-CAM samples:", len(selected))

print("\nResults saved to:")
print(RESULTS)

print("\nOriginal models remain unchanged.")

print("\nOpen http://127.0.0.1:8988")
print("Press Ctrl+C to stop WebAgg server.")

plt.show(block=True)
