from pathlib import Path

import cv2
import numpy as np
import pandas as pd

import acquisition_augmentation_v1 as v1
import acquisition_augmentation_v2 as v2

from preprocessing import preprocess_image


# ==================================================
# 1. CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parent

TRAIN = (
    ROOT / "reconstructed_dataset/Training"
).resolve()

OLD = (
    ROOT / "results/augmentation_audit/quantitative"
)

OUT = (
    ROOT / "results/augmentation_audit/v2_revalidation"
)

OUT.mkdir(parents=True, exist_ok=True)

DRAWS = 3

EXPERIMENTS = v2.EXPERIMENTS[1:]

KEYS = [
    "path",
    "label",
    "size",
    "experiment",
    "seed"
]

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

assert v1.EXPERIMENTS == v2.EXPERIMENTS

expected = (
    len(paths) *
    len(EXPERIMENTS) *
    DRAWS
)


# ==================================================
# 2. LOAD ORIGINAL V1 RESULTS
# ==================================================

old = pd.read_csv(
    OLD / "draws.csv"
)

assert len(old) == expected

assert old["path"].nunique() == 4552

assert not old.duplicated(KEYS).any()

assert old["path"].str.startswith(
    "Training/"
).all()

assert not old.isna().any().any()

print("=" * 75)
print("BRAINVITA - V1 VS V2 REVALIDATION")
print("=" * 75)

print("Training images:", len(paths))
print("Existing V1 records:", len(old))
print("Expected V2 records:", expected)

print("\nV1 reference integrity: PASS")


# ==================================================
# 3. MEASUREMENT FUNCTIONS
# ==================================================

def edge(image):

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


# ==================================================
# 4. GENERATE V2 OUTPUTS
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

    baseline_edge = edge(baseline)

    non_extreme = (
        (baseline > 0) &
        (baseline < 255)
    )

    midrange = (
        (baseline >= 16) &
        (baseline <= 239)
    )

    size = (
        "<=256"
        if max(image.shape) <= 256
        else ">256"
    )

    for rep in range(DRAWS):

        seed = 420000 + DRAWS * i + rep

        for experiment in EXPERIMENTS:

            output = v2.prepare_augmented_input(
                image,
                experiment,
                seed,
                training=True
            )[:, :, 0].astype(np.uint8)

            difference = cv2.absdiff(
                baseline,
                output
            )

            new_black = output == 0
            new_white = output == 255

            new_extreme = (
                new_black | new_white
            )

            rows.append({

                "path": str(
                    path.relative_to(TRAIN.parent)
                ),

                "label": path.parent.name,

                "size": size,

                "experiment": experiment,

                "seed": seed,

                "changed_pct":
                    100 * float(difference.any()),

                "pixels_changed_pct":
                    100 * np.mean(difference > 0),

                "mae":
                    difference.mean(),

                "edge_ratio":
                    edge(output) / baseline_edge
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

                "midrange_to_zero_pct":
                    percentage(
                        new_black,
                        midrange
                    ),

                "midrange_to_255_pct":
                    percentage(
                        new_white,
                        midrange
                    ),

                "midrange_to_extreme_pct":
                    percentage(
                        new_extreme,
                        midrange
                    ),

                "midrange_pixels":
                    int(midrange.sum())

            })

    if (i + 1) % 250 == 0:

        print(
            f"Processed {i + 1}/{len(paths)}",
            flush=True
        )


new = pd.DataFrame(rows)

assert len(new) == expected

assert not new.duplicated(KEYS).any()

assert new["path"].nunique() == 4552

new.to_csv(
    OUT / "v2_draws.csv",
    index=False
)

print("\nV2 record integrity: PASS")


# ==================================================
# 5. MATCH V1 AND V2 RECORDS
# ==================================================

paired = old.merge(
    new,
    on=KEYS,
    suffixes=("_v1", "_v2"),
    how="outer",
    validate="one_to_one",
    indicator=True
)

assert len(paired) == expected

assert (paired["_merge"] == "both").all()

paired = paired.drop(
    columns="_merge"
)

print("V1-V2 record matching: PASS")


# ==================================================
# 6. VERIFY E2 EQUIVALENCE
# ==================================================

e2 = paired[
    paired["experiment"] == "E2_Intensity"
]

assert len(e2) == 4552 * DRAWS

metrics = [
    "changed_pct",
    "mae",
    "edge_ratio",
    "new_extreme_pct"
]

for metric in metrics:

    a = e2[f"{metric}_v1"]
    b = e2[f"{metric}_v2"]

    maximum_difference = np.max(
        np.abs(a - b)
    )

    print(
        f"E2 {metric:20s} "
        f"max difference: "
        f"{maximum_difference:.10f}"
    )

    assert np.allclose(
        a,
        b,
        atol=1e-6,
        rtol=1e-6
    ), metric

print("Full E2 metric equivalence: PASS")


# ==================================================
# 7. BUILD COMPARISON DATAFRAME
# ==================================================

old = old.copy()
new = new.copy()

old["version"] = "V1"
new["version"] = "V2"

combined = pd.concat(
    [old, new],
    ignore_index=True
)

combined["category"] = np.where(
    combined["label"] == "notumor",
    "NoTumor",
    "Tumor"
)

for name, threshold in [

    ("edge_below_050", 0.50),
    ("edge_below_025", 0.25),
    ("edge_below_010", 0.10)

]:

    combined[name] = (
        combined["edge_ratio"] < threshold
    ).astype(float)

    combined.loc[
        combined["edge_ratio"].isna(),
        name
    ] = np.nan

combined["mae_above_10"] = (
    combined["mae"] > 10
).astype(float)

combined["mae_above_20"] = (
    combined["mae"] > 20
).astype(float)

assert len(combined) == expected * 2


# ==================================================
# 8. COMPARISON SUMMARY
# ==================================================

def summarize(groups, filename):

    summary = combined.groupby(
        groups
    ).agg(

        images=("path", "nunique"),

        draws=("path", "size"),

        changed_pct=(
            "changed_pct",
            "mean"
        ),

        median_mae=(
            "mae",
            "median"
        ),

        p95_mae=(
            "mae",
            lambda x: x.quantile(0.95)
        ),

        p05_edge_ratio=(
            "edge_ratio",
            lambda x: x.quantile(0.05)
        ),

        median_edge_ratio=(
            "edge_ratio",
            "median"
        ),

        p95_edge_ratio=(
            "edge_ratio",
            lambda x: x.quantile(0.95)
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

        mae_above_10_pct=(
            "mae_above_10",
            lambda x: 100 * x.mean()
        ),

        mae_above_20_pct=(
            "mae_above_20",
            lambda x: 100 * x.mean()
        ),

        p95_new_extreme=(
            "new_extreme_pct",
            lambda x: x.quantile(0.95)
        )

    )

    summary.to_csv(OUT / filename)

    return summary


overall = summarize(
    ["experiment", "version"],
    "overall.csv"
)

size = summarize(
    ["experiment", "size", "version"],
    "size.csv"
)

summarize(
    ["experiment", "label", "version"],
    "class.csv"
)

summarize(
    ["experiment", "label", "size", "version"],
    "class_size.csv"
)

binary = summarize(
    [
        "experiment",
        "category",
        "size",
        "version"
    ],
    "binary_size.csv"
)


# ==================================================
# 9. PRINT COMPARATIVE RESULTS
# ==================================================

columns = [

    "changed_pct",
    "median_mae",
    "p95_mae",
    "p05_edge_ratio",
    "edge_below_050_pct",
    "edge_below_025_pct",
    "edge_below_010_pct",
    "p95_new_extreme"

]

print("\n" + "=" * 75)
print("OVERALL V1 VS V2 COMPARISON")
print("=" * 75)

print(
    overall[columns]
    .round(3)
    .to_string()
)

print("\n" + "=" * 75)
print("RESOLUTION-WISE V1 VS V2 COMPARISON")
print("=" * 75)

print(
    size[columns]
    .round(3)
    .to_string()
)

print("\n" + "=" * 75)
print("TUMOR VS NO-TUMOR COMPARISON")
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
# 10. V2 CLIPPING ANALYSIS
# ==================================================

new["midrange_above_05"] = (
    new["midrange_to_extreme_pct"] > 5
).astype(float)

new.loc[
    new["midrange_to_extreme_pct"].isna(),
    "midrange_above_05"
] = np.nan

clipping = new.groupby(
    ["experiment", "size"]
).agg(

    draws=("path", "size"),

    p95_new_black=(
        "new_black_pct",
        lambda x: x.quantile(0.95)
    ),

    p95_new_white=(
        "new_white_pct",
        lambda x: x.quantile(0.95)
    ),

    p95_midrange_extreme=(
        "midrange_to_extreme_pct",
        lambda x: x.quantile(0.95)
    ),

    max_midrange_extreme=(
        "midrange_to_extreme_pct",
        "max"
    ),

    midrange_above_05_pct=(
        "midrange_above_05",
        lambda x: 100 * x.mean()
    )

)

clipping.to_csv(
    OUT / "v2_clipping.csv"
)

print("\n" + "=" * 75)
print("V2 INTENSITY CLIPPING ANALYSIS")
print("=" * 75)

print(
    clipping.round(3).to_string()
)


# ==================================================
# 11. MATCHED DEGRADATION COMPARISON
# ==================================================

paired["edge_ratio_delta"] = (
    paired["edge_ratio_v2"] -
    paired["edge_ratio_v1"]
)

paired["mae_delta"] = (
    paired["mae_v2"] -
    paired["mae_v1"]
)

paired["severe_v1"] = (
    paired["edge_ratio_v1"] < 0.25
)

paired["severe_v2"] = (
    paired["edge_ratio_v2"] < 0.25
)

paired["transition"] = np.select(

    [
        paired["severe_v1"] &
        ~paired["severe_v2"],

        ~paired["severe_v1"] &
        paired["severe_v2"],

        paired["severe_v1"] &
        paired["severe_v2"]
    ],

    [
        "Resolved",
        "Newly_flagged",
        "Persistent"
    ],

    default="Neither"

)

valid_edges = (
    paired["edge_ratio_v1"].notna() &
    paired["edge_ratio_v2"].notna()
)

paired.loc[
    ~valid_edges,
    "transition"
] = "Unavailable"

transitions = pd.crosstab(

    [
        paired["experiment"],
        paired["size"]
    ],

    paired["transition"]

)

transitions.to_csv(
    OUT / "degradation_transitions.csv"
)

paired.to_csv(
    OUT / "matched_comparison.csv",
    index=False
)

print("\n" + "=" * 75)
print("MATCHED DEGRADATION TRANSITIONS")
print("=" * 75)

print(transitions.to_string())


# ==================================================
# 12. IMAGE-LEVEL REPEATED DEGRADATION
# ==================================================

e3 = combined[
    combined["experiment"] == "E3_Combined"
]

image_summary = e3.groupby(

    [
        "version",
        "path",
        "label",
        "size"
    ]

).agg(

    severe_draws=(
        "edge_below_025",
        "sum"
    ),

    valid_draws=(
        "edge_below_025",
        "count"
    ),

    minimum_edge=(
        "edge_ratio",
        "min"
    )

).reset_index()

image_summary.to_csv(
    OUT / "image_level_comparison.csv",
    index=False
)

complete = image_summary[
    image_summary["valid_draws"] == DRAWS
]

print("\n" + "=" * 75)
print("E3 REPEATED IMAGE-LEVEL DEGRADATION")
print("=" * 75)

print(

    pd.crosstab(

        complete["version"],

        complete["severe_draws"]

    ).to_string()

)


# ==================================================
# 13. WORST V2 CASES
# ==================================================

worst = new[
    new["experiment"] == "E3_Combined"
].sort_values(

    "edge_ratio"

).drop_duplicates(

    "path"

).head(15)

worst.to_csv(
    OUT / "worst_v2_edges.csv",
    index=False
)

worst_tumors = new[

    (new["experiment"] == "E3_Combined") &
    (new["label"] != "notumor")

].sort_values(

    "edge_ratio"

).drop_duplicates(

    "path"

).head(15)

worst_tumors.to_csv(
    OUT / "worst_v2_tumor_edges.csv",
    index=False
)

print("\n" + "=" * 75)
print("WORST V2 TUMOR EDGE CASES")
print("=" * 75)

print(

    worst_tumors[
        [
            "path",
            "size",
            "seed",
            "mae",
            "edge_ratio",
            "midrange_to_extreme_pct"
        ]
    ].round(4).to_string(index=False)

)


# ==================================================
# 14. COMPLETION
# ==================================================

print("\n" + "=" * 75)
print("V1 VS V2 REVALIDATION COMPLETED")
print("=" * 75)

print("V1 records:", len(old))
print("V2 records:", len(new))
print("Matched records:", len(paired))

print("\nV2 missing measurements:")
print(new.isna().sum().to_string())

print("\nOriginal augmentation files unchanged.")
print("No dataset images modified.")
print("No model inference performed.")
print("No model training performed.")
print("Validation partition NOT accessed.")
print("Testing partition NOT accessed.")
print("Results saved:", OUT)
