from pathlib import Path
from contextlib import contextmanager

import cv2
import numpy as np
import pandas as pd

import acquisition_augmentation as aug
from preprocessing import preprocess_image


# ==================================================
# 1. CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parent

TRAIN = (
    ROOT / "reconstructed_dataset/Training"
).resolve()

OUT = (
    ROOT / "results/augmentation_audit/isolation"
)

OUT.mkdir(parents=True, exist_ok=True)

DRAWS = 3

PROBABILITY_KEYS = [
    "resolution_probability",
    "blur_probability",
    "noise_probability",
    "jpeg_probability",
    "gamma_probability",
    "contrast_probability"
]

EXPERIMENTS = {
    "T1_Resolution": [
        "resolution_probability"
    ],
    "T2_Blur": [
        "blur_probability"
    ],
    "T3_Noise": [
        "noise_probability"
    ],
    "T4_JPEG": [
        "jpeg_probability"
    ],
    "T5_Gamma": [
        "gamma_probability"
    ],
    "T6_Contrast": [
        "contrast_probability"
    ],
    "T7_Resolution_Blur": [
        "resolution_probability",
        "blur_probability"
    ]
}

paths = sorted(
    p for p in TRAIN.glob("*/*")
    if p.suffix.lower() in {
        ".jpg", ".jpeg", ".png"
    }
)

assert len(paths) == 4552

assert all(
    p.resolve().is_relative_to(TRAIN)
    for p in paths
)

assert all(
    key in aug.CONFIG
    for key in PROBABILITY_KEYS
)

ORIGINAL_CONFIG = aug.CONFIG.copy()


# ==================================================
# 2. TEMPORARY TRANSFORMATION ISOLATION
# ==================================================

@contextmanager
def isolate_transformations(active):

    saved = aug.CONFIG.copy()

    try:

        for key in PROBABILITY_KEYS:
            aug.CONFIG[key] = float(
                key in active
            )

        yield

    finally:

        aug.CONFIG.clear()
        aug.CONFIG.update(saved)


# ==================================================
# 3. MEASUREMENT FUNCTIONS
# ==================================================

def edge_variance(image):

    return cv2.Laplacian(
        image,
        cv2.CV_32F
    ).var()


def percentage(condition, mask):

    if not mask.any():
        return np.nan

    return 100 * np.mean(
        condition[mask]
    )


def measure(base, output):

    difference = cv2.absdiff(
        base,
        output
    )

    baseline_edge = edge_variance(base)

    non_extreme = (
        (base > 0) &
        (base < 255)
    )

    near_black = (
        (base >= 1) &
        (base <= 15)
    )

    near_white = (
        (base >= 240) &
        (base <= 254)
    )

    mid_range = (
        (base >= 16) &
        (base <= 239)
    )

    new_black = output == 0
    new_white = output == 255

    new_extreme = (
        new_black | new_white
    )

    return {

        "image_changed":
            int(difference.any()),

        "pixels_changed_pct":
            100 * np.mean(difference > 0),

        "mae":
            difference.mean(),

        "edge_ratio":
            edge_variance(output) / baseline_edge
            if baseline_edge > 0
            else np.nan,

        "new_extreme_pct":
            percentage(
                new_extreme,
                non_extreme
            ),

        "new_black_pct":
            percentage(
                new_black,
                non_extreme
            ),

        "new_white_pct":
            percentage(
                new_white,
                non_extreme
            ),

        "near_black_to_zero_pct":
            percentage(
                new_black,
                near_black
            ),

        "near_white_to_255_pct":
            percentage(
                new_white,
                near_white
            ),

        "midrange_to_zero_pct":
            percentage(
                new_black,
                mid_range
            ),

        "midrange_to_255_pct":
            percentage(
                new_white,
                mid_range
            ),

        "midrange_to_extreme_pct":
            percentage(
                new_extreme,
                mid_range
            ),

        "midrange_pixels":
            int(mid_range.sum())

    }


# ==================================================
# 4. BASELINE CONSISTENCY CHECK
# ==================================================

print("=" * 75)
print("BRAINVITA - TRANSFORMATION ISOLATION AUDIT")
print("=" * 75)

print("Training images:", len(paths))
print("Experiments:", len(EXPERIMENTS))
print("Draws per image:", DRAWS)

print(
    "Expected measurements:",
    len(paths) * len(EXPERIMENTS) * DRAWS
)

print("\nVerifying baseline consistency...")

for path in paths[::100]:

    image = cv2.imread(str(path), 0)

    assert image is not None

    baseline = preprocess_image(
        image,
        "P2_Normalization"
    )

    with isolate_transformations([]):

        output = aug.prepare_augmented_input(
            image,
            "E3_Combined",
            420000,
            training=True
        )[:, :, 0].astype(np.uint8)

    assert np.array_equal(
        baseline,
        output
    ), path

print("Baseline consistency: PASS")


# ==================================================
# 5. INDIVIDUAL TRANSFORMATION EXPERIMENTS
# ==================================================

rows = []

for i, path in enumerate(paths):

    image = cv2.imread(str(path), 0)

    if image is None:
        raise ValueError(path)

    baseline = preprocess_image(
        image,
        "P2_Normalization"
    )

    max_dimension = max(image.shape)

    size = (
        "<=256"
        if max_dimension <= 256
        else ">256"
    )

    for rep in range(DRAWS):

        seed = 420000 + DRAWS * i + rep

        for experiment, active in EXPERIMENTS.items():

            with isolate_transformations(active):

                output = aug.prepare_augmented_input(
                    image,
                    "E3_Combined",
                    seed,
                    training=True
                )[:, :, 0].astype(np.uint8)

            assert output.shape == baseline.shape

            metrics = measure(
                baseline,
                output
            )

            rows.append({

                "path": str(
                    path.relative_to(TRAIN.parent)
                ),

                "label": path.parent.name,

                "size": size,

                "max_dimension": max_dimension,

                "experiment": experiment,

                "seed": seed,

                **metrics

            })

    if (i + 1) % 250 == 0:

        print(
            f"Processed {i + 1}/{len(paths)}",
            flush=True
        )


# ==================================================
# 6. DATA INTEGRITY
# ==================================================

df = pd.DataFrame(rows)

expected = (
    len(paths) *
    len(EXPERIMENTS) *
    DRAWS
)

assert len(df) == expected

assert df["path"].nunique() == 4552

assert not df.duplicated(
    ["path", "experiment", "seed"]
).any()

assert (
    df.groupby(
        ["path", "experiment"]
    ).size() == DRAWS
).all()

assert aug.CONFIG == ORIGINAL_CONFIG

print("\nData integrity: PASS")
print("Original configuration restored: PASS")


# ==================================================
# 7. SCREENING THRESHOLDS
# ==================================================

df["edge_below_050"] = (
    df["edge_ratio"] < 0.50
).astype(float)

df["edge_below_025"] = (
    df["edge_ratio"] < 0.25
).astype(float)

df["edge_below_010"] = (
    df["edge_ratio"] < 0.10
).astype(float)

df["midrange_extreme_above_05"] = (
    df["midrange_to_extreme_pct"] > 5
).astype(float)

df.loc[
    df["edge_ratio"].isna(),
    [
        "edge_below_050",
        "edge_below_025",
        "edge_below_010"
    ]
] = np.nan

df.loc[
    df["midrange_to_extreme_pct"].isna(),
    "midrange_extreme_above_05"
] = np.nan

df["category"] = np.where(
    df["label"] == "notumor",
    "NoTumor",
    "Tumor"
)

df.to_csv(
    OUT / "isolation_draws.csv",
    index=False
)


# ==================================================
# 8. SUMMARY FUNCTION
# ==================================================

def summarize(groups, filename):

    summary = df.groupby(groups).agg(

        images=("path", "nunique"),

        draws=("path", "size"),

        changed_pct=(
            "image_changed",
            lambda x: 100 * x.mean()
        ),

        median_mae=("mae", "median"),

        p95_mae=(
            "mae",
            lambda x: x.quantile(0.95)
        ),

        median_edge_ratio=(
            "edge_ratio",
            "median"
        ),

        p05_edge_ratio=(
            "edge_ratio",
            lambda x: x.quantile(0.05)
        ),

        edge_below_050_pct=(
            "edge_below_050",
            lambda x: 100 * x.mean()
        ),

        edge_below_025_pct=(
            "edge_below_025",
            lambda x: 100 * x.mean()
        ),

        edge_below_010_pct=(
            "edge_below_010",
            lambda x: 100 * x.mean()
        ),

        p95_new_extreme=(
            "new_extreme_pct",
            lambda x: x.quantile(0.95)
        ),

        p95_new_black=(
            "new_black_pct",
            lambda x: x.quantile(0.95)
        ),

        p95_new_white=(
            "new_white_pct",
            lambda x: x.quantile(0.95)
        ),

        p95_midrange_to_zero=(
            "midrange_to_zero_pct",
            lambda x: x.quantile(0.95)
        ),

        p95_midrange_to_255=(
            "midrange_to_255_pct",
            lambda x: x.quantile(0.95)
        ),

        p95_midrange_extreme=(
            "midrange_to_extreme_pct",
            lambda x: x.quantile(0.95)
        ),

        midrange_extreme_above_05_pct=(
            "midrange_extreme_above_05",
            lambda x: 100 * x.mean()
        )

    )

    summary.to_csv(OUT / filename)

    return summary


# ==================================================
# 9. GENERATE REPORTS
# ==================================================

overall = summarize(
    ["experiment"],
    "overall.csv"
)

size = summarize(
    ["experiment", "size"],
    "size.csv"
)

summarize(
    ["experiment", "label"],
    "class.csv"
)

summarize(
    ["experiment", "label", "size"],
    "class_size.csv"
)

binary = summarize(
    ["experiment", "category", "size"],
    "binary_size.csv"
)


# ==================================================
# 10. EDGE DEGRADATION REPORT
# ==================================================

edge_columns = [

    "images",
    "changed_pct",
    "median_mae",
    "p95_mae",
    "p05_edge_ratio",
    "edge_below_050_pct",
    "edge_below_025_pct",
    "edge_below_010_pct"

]

print("\n" + "=" * 75)
print("INDIVIDUAL TRANSFORMATION EFFECTS")
print("=" * 75)

print(
    overall[edge_columns]
    .round(3)
    .to_string()
)

print("\n" + "=" * 75)
print("RESOLUTION-WISE EDGE DEGRADATION")
print("=" * 75)

print(
    size[edge_columns]
    .round(3)
    .to_string()
)

print("\n" + "=" * 75)
print("TUMOR VS NO-TUMOR EDGE DEGRADATION")
print("=" * 75)

print(
    binary[
        [
            "images",
            "p05_edge_ratio",
            "edge_below_025_pct"
        ]
    ].round(3).to_string()
)


# ==================================================
# 11. INTENSITY CLIPPING REPORT
# ==================================================

clipping_columns = [

    "p95_new_extreme",
    "p95_new_black",
    "p95_new_white",
    "p95_midrange_to_zero",
    "p95_midrange_to_255",
    "p95_midrange_extreme",
    "midrange_extreme_above_05_pct"

]

print("\n" + "=" * 75)
print("INTENSITY CLIPPING ISOLATION")
print("=" * 75)

print(
    overall[clipping_columns]
    .round(3)
    .to_string()
)

print("\n" + "=" * 75)
print("RESOLUTION-WISE INTENSITY CLIPPING")
print("=" * 75)

print(
    size[clipping_columns]
    .round(3)
    .to_string()
)


# ==================================================
# 12. WORST CASES
# ==================================================

worst_edges = (

    df.sort_values("edge_ratio")

    .drop_duplicates(
        ["experiment", "path"]
    )

    .groupby("experiment")
    .head(10)

)

worst_edges.to_csv(
    OUT / "worst_edges.csv",
    index=False
)

worst_midrange = (

    df.sort_values(
        "midrange_to_extreme_pct",
        ascending=False
    )

    .drop_duplicates(
        ["experiment", "path"]
    )

    .groupby("experiment")
    .head(10)

)

worst_midrange.to_csv(
    OUT / "worst_midrange_clipping.csv",
    index=False
)


# ==================================================
# 13. COMPLETION
# ==================================================

print("\n" + "=" * 75)
print("TRANSFORMATION ISOLATION COMPLETED")
print("=" * 75)

print("Training images:", len(paths))
print("Total measurements:", len(df))
print("Missing measurements:")
print(df.isna().sum().to_string())

print("\nOriginal configuration restored.")
print("No dataset images modified.")
print("No model inference performed.")
print("No model training performed.")
print("Testing partition NOT accessed.")
print("Results saved:", OUT)
