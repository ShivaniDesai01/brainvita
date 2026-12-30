
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from preprocessing import (
    PIPELINES,
    preprocess_image,
    prepare_model_input
)


ROOT = Path(__file__).resolve().parent

DATASET = ROOT / "reconstructed_dataset"

REPORTS = (
    ROOT / "results"
    / "controlled_preprocessing"
)

SEED = 42
SAMPLES = 100

rng = np.random.default_rng(SEED)

print("=" * 60)
print("BRAINVITA - Preprocessing Verification")
print("=" * 60)

total = 0

for pipeline in PIPELINES:

    print("\nPipeline:", pipeline)

    csv_path = (
        REPORTS / f"{pipeline}_features.csv"
    )

    df = pd.read_csv(csv_path)

    df = df[df["split"] == "Training"]

    indices = rng.choice(
        len(df),
        size=min(SAMPLES, len(df)),
        replace=False
    )

    samples = df.iloc[indices]

    passed = 0

    for _, row in samples.iterrows():

        relative = Path(row["path"])

        assert relative.parts[0] == "Training"
        assert ".." not in relative.parts
        assert not relative.is_absolute()

        path = DATASET / relative

        image = cv2.imread(
            str(path),
            cv2.IMREAD_GRAYSCALE
        )

        processed = preprocess_image(
            image,
            pipeline
        )

        model_input = prepare_model_input(
            image,
            pipeline
        )

        sharpness = cv2.Laplacian(
            processed,
            cv2.CV_64F
        ).var()

        assert processed.shape == (224, 224)

        assert processed.dtype == np.uint8

        assert model_input.shape == (
            224, 224, 3
        )

        assert model_input.dtype == np.float32

        assert model_input.min() >= 0

        assert model_input.max() <= 255

        for channel in range(3):

            assert np.array_equal(
                model_input[:, :, channel],
                processed
            )

        assert np.isclose(
            processed.mean(),
            row["mean_intensity"],
            atol=1e-6
        ), f"Intensity mismatch: {path}"

        assert np.isclose(
            processed.std(),
            row["contrast"],
            atol=1e-6
        ), f"Contrast mismatch: {path}"

        assert np.isclose(
            sharpness,
            row["sharpness"],
            atol=1e-6
        ), f"Sharpness mismatch: {path}"

        passed += 1
        total += 1

    print("Samples verified:", passed)
    print("Feature comparison: PASSED")
    print("Input shape: PASSED")
    print("Data type: PASSED")
    print("Pixel range: PASSED")
    print("RGB conversion: PASSED")


print("\n" + "=" * 60)
print("PREPROCESSING VERIFICATION COMPLETED")
print("=" * 60)

print("Pipelines verified:", len(PIPELINES))
print("Total samples verified:", total)

print("\nTesting partition was not accessed.")
print("No dataset images were modified.")
print("No existing models were modified.")
