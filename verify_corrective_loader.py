from pathlib import Path
import ast
import hashlib

import cv2
import numpy as np
import tensorflow as tf

from preprocessing import (
    CLASSES,
    IMAGE_SIZE,
    load_image
)

from acquisition_augmentation_v2 import (
    EXPERIMENTS,
    prepare_augmented_input
)


# ==================================================
# 1. CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parent

TRAIN = ROOT / "reconstructed_dataset/Training"

SEED = 42
BATCH_SIZE = 16

tf.keras.utils.set_random_seed(SEED)
tf.config.experimental.enable_op_determinism()


# ==================================================
# 2. EXTRACT DATASET LOADER
# ==================================================

source = (
    ROOT / "train_corrective_cnn.py"
).read_text()

tree = ast.parse(source)

nodes = [
    node
    for node in tree.body
    if isinstance(node, ast.FunctionDef)
    and node.name == "make_dataset"
]

assert len(nodes) == 1

module = ast.Module(
    body=nodes,
    type_ignores=[]
)

exec(
    compile(
        module,
        "<corrective_loader>",
        "exec"
    ),
    globals()
)

print("=" * 65)
print("BRAINVITA - CORRECTIVE LOADER VERIFICATION")
print("=" * 65)

print("Loader extraction: PASS")


# ==================================================
# 3. SELECT TRAINING SAMPLES
# ==================================================

paths = []
labels = []

for index, label in enumerate(CLASSES):

    candidates = sorted(
        p for p in (TRAIN / label).glob("*")
        if p.suffix.lower() in {
            ".jpg", ".jpeg", ".png"
        }
    )

    rng = np.random.default_rng(SEED + index)

    selected = rng.choice(
        len(candidates),
        16,
        replace=False
    )

    for i in selected:

        paths.append(str(candidates[i]))
        labels.append(index)


paths = np.asarray(paths)

labels = np.asarray(
    labels,
    dtype=np.int32
)

assert len(paths) == 64

print("Training samples:", len(paths))


# ==================================================
# 4. DATASET COLLECTION
# ==================================================

def collect(dataset):

    images = []
    targets = []

    for x, y in dataset:

        images.append(x.numpy())
        targets.append(y.numpy())

    return (
        np.concatenate(images),
        np.concatenate(targets)
    )


def digest(image):

    return hashlib.sha256(
        image.tobytes()
    ).hexdigest()


def records(images, targets):

    return sorted(
        (int(label), digest(image))
        for image, label in zip(images, targets)
    )


# ==================================================
# 5. EXPECTED BASELINE
# ==================================================

baseline = np.stack([
    load_image(path, "P2_Normalization")
    for path in paths
])

baseline_records = records(
    baseline,
    labels
)


# ==================================================
# 6. TEST ALL EXPERIMENTS
# ==================================================

reference_orders = []

for experiment in EXPERIMENTS:

    print("\n" + "-" * 65)
    print("EXPERIMENT:", experiment)
    print("-" * 65)

    tf.keras.utils.set_random_seed(SEED)

    dataset = make_dataset(
        paths,
        labels,
        experiment,
        training=True
    )

    x1, y1 = collect(dataset)
    x2, y2 = collect(dataset)

    assert x1.shape == (64, 224, 224, 3)
    assert x2.shape == x1.shape

    assert x1.dtype == np.float32
    assert x2.dtype == np.float32

    assert np.isfinite(x1).all()
    assert np.isfinite(x2).all()

    assert x1.min() >= 0
    assert x1.max() <= 255

    assert x2.min() >= 0
    assert x2.max() <= 255

    print("Shape, dtype and range: PASS")

    assert np.array_equal(
        np.bincount(y1, minlength=4),
        np.bincount(labels, minlength=4)
    )

    assert np.array_equal(
        np.bincount(y2, minlength=4),
        np.bincount(labels, minlength=4)
    )

    print("Class distribution: PASS")

    reference_orders.append(
        (y1.copy(), y2.copy())
    )

    # Recreate the same dataset.

    tf.keras.utils.set_random_seed(SEED)

    repeated = make_dataset(
        paths,
        labels,
        experiment,
        training=True
    )

    xr1, yr1 = collect(repeated)
    xr2, yr2 = collect(repeated)

    assert np.array_equal(x1, xr1)
    assert np.array_equal(y1, yr1)

    assert np.array_equal(x2, xr2)
    assert np.array_equal(y2, yr2)

    print("Run reproducibility: PASS")

    r1 = records(x1, y1)
    r2 = records(x2, y2)

    if experiment == "E0_Baseline":

        assert r1 == baseline_records
        assert r2 == baseline_records

        print("Baseline equivalence: PASS")

    else:

        assert r1 != baseline_records
        assert r2 != baseline_records
        assert r1 != r2

        print("Augmentation active: PASS")
        print("Iteration-varying augmentation: PASS")

    # Verify evaluation-mode preprocessing.

    evaluation = make_dataset(
        paths,
        labels,
        experiment,
        training=False
    )

    xv, yv = collect(evaluation)

    assert np.array_equal(xv, baseline)
    assert np.array_equal(yv, labels)

    print("Evaluation preprocessing: PASS")
    print("Evaluation ordering: PASS")


# ==================================================
# 7. CROSS-EXPERIMENT ORDER VERIFICATION
# ==================================================

for first, second in reference_orders[1:]:

    assert np.array_equal(
        first,
        reference_orders[0][0]
    )

    assert np.array_equal(
        second,
        reference_orders[0][1]
    )

print("\nCross-experiment label ordering: PASS")


# ==================================================
# 8. COMPLETION
# ==================================================

print("\n" + "=" * 65)
print("ALL CORRECTIVE LOADER CHECKS PASSED")
print("=" * 65)

print("Experiments tested:", len(EXPERIMENTS))
print("Training samples:", len(paths))
print("No model training performed.")
print("No dataset modifications.")
print("Validation partition NOT accessed.")
print("Testing partition NOT accessed.")
