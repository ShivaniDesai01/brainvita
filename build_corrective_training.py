from pathlib import Path
import ast
import hashlib
import re

ROOT = Path(__file__).resolve().parent

SOURCE = ROOT / "train_controlled_cnn.py"
TARGET = ROOT / "train_corrective_cnn.py"

assert SOURCE.is_file()
assert not TARGET.exists(), "Target already exists"

source = SOURCE.read_text()
code = source

original_hash = hashlib.sha256(
    SOURCE.read_bytes()
).hexdigest()


def replace_once(old, new):

    global code

    count = code.count(old)

    if count != 1:
        raise RuntimeError(
            f"Expected one match, found {count}: {old}"
        )

    code = code.replace(old, new, 1)


# ==================================================
# 1. IMPORT V2 AUGMENTATION
# ==================================================

replace_once(
    "import numpy as np",
    """import cv2
import numpy as np

from acquisition_augmentation_v2 import (
    EXPERIMENTS,
    CONFIG as AUGMENTATION_CONFIG,
    prepare_augmented_input
)"""
)


# ==================================================
# 2. SEPARATE OUTPUT DIRECTORY
# ==================================================

replace_once(
    'OUTPUT = ROOT / "results" / "controlled_cnn"',
    'OUTPUT = ROOT / "results" / "corrective_cnn"'
)


# ==================================================
# 3. COMMAND-LINE EXPERIMENT SELECTION
# ==================================================

replace_once(
    '"--pipeline",',
    '"--experiment",'
)

replace_once(
    'choices=PIPELINES + ["all"]',
    'choices=EXPERIMENTS + ["all"]'
)

code = code.replace(
    "args.pipeline",
    "args.experiment"
)


# ==================================================
# 4. REPLACE TRAINING DATASET LOADER
# ==================================================

new_loader = '''
def make_dataset(
    paths,
    labels,
    pipeline,
    training=False
):

    if pipeline not in EXPERIMENTS:
        raise ValueError(
            f"Unknown experiment: {pipeline}"
        )

    def read_training_image(
        sample,
        random_seed
    ):

        path, label, image_index = sample

        def numpy_loader(
            raw_path,
            raw_index,
            raw_seed
        ):

            decoded = raw_path.decode("utf-8")

            image = cv2.imread(
                decoded,
                cv2.IMREAD_GRAYSCALE
            )

            if image is None:
                raise ValueError(
                    f"Unreadable image: {decoded}"
                )

            seed = np.random.SeedSequence([
                SEED,
                int(raw_index),
                int(raw_seed)
            ])

            seed = int(
                seed.generate_state(
                    1,
                    dtype=np.uint64
                )[0]
            )

            return prepare_augmented_input(
                image,
                experiment=pipeline,
                seed=seed,
                training=True
            )

        image = tf.numpy_function(
            numpy_loader,
            [
                path,
                image_index,
                random_seed
            ],
            tf.float32
        )

        image.set_shape(
            (IMAGE_SIZE, IMAGE_SIZE, 3)
        )

        label.set_shape(())

        return image, label

    def read_validation_image(path, label):

        def numpy_loader(raw_path):

            return load_image(
                raw_path.decode("utf-8"),
                "P2_Normalization"
            )

        image = tf.numpy_function(
            numpy_loader,
            [path],
            tf.float32
        )

        image.set_shape(
            (IMAGE_SIZE, IMAGE_SIZE, 3)
        )

        label.set_shape(())

        return image, label

    if training:

        indices = np.arange(
            len(paths),
            dtype=np.int64
        )

        dataset = tf.data.Dataset.from_tensor_slices(
            (paths, labels, indices)
        )

        dataset = dataset.shuffle(
            len(paths),
            seed=SEED,
            reshuffle_each_iteration=True
        )

        random_seeds = tf.data.Dataset.random(
            seed=SEED + 1000,
            rerandomize_each_iteration=True
        )

        dataset = tf.data.Dataset.zip(
            (dataset, random_seeds)
        )

        dataset = dataset.map(
            read_training_image,
            num_parallel_calls=4,
            deterministic=True
        )

    else:

        dataset = tf.data.Dataset.from_tensor_slices(
            (paths, labels)
        )

        dataset = dataset.map(
            read_validation_image,
            num_parallel_calls=4,
            deterministic=True
        )

    dataset = dataset.batch(BATCH_SIZE)

    dataset = dataset.prefetch(2)

    return dataset


'''

tree = ast.parse(code)

matches = [
    node
    for node in tree.body
    if isinstance(node, ast.FunctionDef)
    and node.name == "make_dataset"
]

assert len(matches) == 1, (
    "Expected exactly one make_dataset function"
)

node = matches[0]

lines = code.splitlines(keepends=True)

start = node.lineno - 1
end = node.end_lineno

code = (
    "".join(lines[:start])
    + new_loader.strip()
    + "\n"
    + "".join(lines[end:])
)

print("Dataset loader replacement: PASS")


# ==================================================
# 5. RECORD AUGMENTATION CONFIGURATION
# ==================================================

replace_once(
    '"smoke_test": args.smoke_test',
    '''"smoke_test": args.smoke_test,
        "experiment": pipeline,
        "preprocessing": "P2_Normalization",
        "augmentation_version": "V2",
        "augmentation_config": AUGMENTATION_CONFIG,
        "augmentation_seed": SEED + 1000,
        "epoch_varying_augmentation": True'''
)


# ==================================================
# 6. EXPERIMENT EXECUTION
# ==================================================

replace_once(
    """selected_pipelines = (
    PIPELINES""",
    """selected_pipelines = (
    EXPERIMENTS"""
)

replace_once(
    "for pipeline in PIPELINES:",
    "for pipeline in EXPERIMENTS:"
)


# ==================================================
# 7. REPORT TITLES
# ==================================================

code = code.replace(
    "Controlled CNN Training",
    "Corrective CNN Training"
)

code = code.replace(
    "CONTROLLED CNN COMPARISON",
    "CORRECTIVE CNN COMPARISON"
)

code = code.replace(
    "Controlled CNN Comparison",
    "Corrective CNN Comparison"
)

code = code.replace(
    "CONTROLLED CNN EXECUTION COMPLETED",
    "CORRECTIVE CNN EXECUTION COMPLETED"
)


# ==================================================
# 8. STATIC VALIDATION
# ==================================================

ast.parse(code)

compile(
    code,
    str(TARGET),
    "exec"
)

assert hashlib.sha256(
    SOURCE.read_bytes()
).hexdigest() == original_hash

assert 'args.pipeline' not in code

assert 'rerandomize_each_iteration=True' in code

assert '"P2_Normalization"' in code

assert 'results" / "corrective_cnn"' in code


# ==================================================
# 9. SAVE NEW SCRIPT
# ==================================================

with TARGET.open("x") as file:
    file.write(code)

print("=" * 65)
print("CORRECTIVE TRAINING SCRIPT GENERATED")
print("=" * 65)

print("Source:", SOURCE.name)
print("Target:", TARGET.name)

print(
    "Original lines:",
    len(source.splitlines())
)

print(
    "Corrective lines:",
    len(code.splitlines())
)

print("Syntax verification: PASS")
print("Original source preservation: PASS")
print("V2 integration: COMPLETE")

print("\nNo model training performed.")
print("No dataset modifications.")
