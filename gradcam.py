
import os

os.environ["TF_FORCE_GPU_ALLOW_GROWTH"] = "true"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import tensorflow as tf

for gpu in tf.config.list_physical_devices("GPU"):
    tf.config.experimental.set_memory_growth(
        gpu, True
    )

import json
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("WebAgg")

matplotlib.rcParams["webagg.address"] = "127.0.0.1"
matplotlib.rcParams["webagg.port"] = 8988
matplotlib.rcParams["webagg.open_in_browser"] = False

import matplotlib.pyplot as plt

# ==========================================
# 1. CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parent

MODEL_DIR = ROOT / "model"
DATASET = ROOT / "cleaned_dataset" / "Testing"
RESULTS = ROOT / "results" / "gradcam"

RESULTS.mkdir(parents=True, exist_ok=True)

IMG_SIZE = 224

EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp"
}

with open(MODEL_DIR / "class_names.json") as file:
    CLASSES = json.load(file)

with open(MODEL_DIR / "decision_config.json") as file:
    config = json.load(file)

THRESHOLD = config["tumor_threshold"]

NO_TUMOR = CLASSES.index("notumor")

TUMOR_CLASSES = [
    i for i in range(len(CLASSES))
    if i != NO_TUMOR
]

DISPLAY_NAMES = {
    "glioma": "Glioma",
    "meningioma": "Meningioma",
    "notumor": "No Tumor",
    "pituitary": "Pituitary"
}

# ==========================================
# 2. LOAD TRAINED MODEL
# ==========================================

def load_model():

    model = tf.keras.models.load_model(
        MODEL_DIR / config["model_file"],
        compile=False
    )

    return model


# ==========================================
# 3. IMAGE PREPROCESSING
# ==========================================

def preprocess_image(image_path):

    image = tf.io.read_file(str(image_path))

    image = tf.io.decode_image(
        image,
        channels=3,
        expand_animations=False
    )

    image.set_shape([None, None, 3])

    original_image = image.numpy()

    image = tf.image.resize_with_pad(
        image,
        IMG_SIZE,
        IMG_SIZE
    )

    image = tf.cast(image, tf.float32)

    image_batch = tf.expand_dims(
        image, axis=0
    )

    return original_image, image_batch


# ==========================================
# 4. BUILD GRAD-CAM FEATURE MODEL
# ==========================================

def build_gradcam_model(model):

    backbone = model.get_layer(
        "efficientnetb0"
    )

    grad_model = tf.keras.Model(
        inputs=backbone.input,

        outputs=[
            backbone.get_layer(
                "top_conv"
            ).output,

            backbone.output
        ]
    )

    return grad_model


# ==========================================
# 5. PREDICTION DECISION RULE
# ==========================================

def make_prediction(probabilities):

    tumor_score = float(
        1 - probabilities[NO_TUMOR]
    )

    if tumor_score >= THRESHOLD:

        predicted_index = max(
            TUMOR_CLASSES,
            key=lambda i: probabilities[i]
        )

    else:

        predicted_index = NO_TUMOR

    return predicted_index, tumor_score


# ==========================================
# 6. GENERATE GRAD-CAM HEATMAP
# ==========================================

def generate_gradcam(
    model,
    grad_model,
    image_batch,
    class_index
):

    with tf.GradientTape() as tape:

        tape.watch(image_batch)

        x = model.get_layer(
            "data_augmentation"
        )(image_batch, training=False)

        conv_outputs, features = grad_model(
            x, training=False
        )

        x = model.get_layer(
            "global_average_pooling2d"
        )(features)

        x = model.get_layer(
            "dropout"
        )(x, training=False)

        predictions = model.get_layer(
            "dense"
        )(x)

        # Target the final predicted class

        class_score = predictions[
            :, class_index
        ]

    gradients = tape.gradient(
        class_score,
        conv_outputs
    )

    if gradients is None:

        raise RuntimeError(
            "Grad-CAM gradients are disconnected."
        )

    # Calculate importance of each channel

    weights = tf.reduce_mean(
        gradients,
        axis=(0, 1, 2)
    )

    conv_outputs = conv_outputs[0]

    heatmap = tf.reduce_sum(
        conv_outputs * weights,
        axis=-1
    )

    # Retain positive contributions

    heatmap = tf.maximum(
        heatmap, 0
    )

    # Normalize between 0 and 1

    heatmap = tf.math.divide_no_nan(
        heatmap,
        tf.reduce_max(heatmap)
    )

    return heatmap.numpy(), predictions.numpy()[0]


# ==========================================
# 7. CREATE HEATMAP OVERLAY
# ==========================================

def create_overlay(
    image_batch,
    heatmap,
    alpha=0.4
):

    image = image_batch[0].numpy()

    image = np.clip(
        image / 255.0,
        0,
        1
    )

    resized_heatmap = tf.image.resize(
        heatmap[..., np.newaxis],
        (IMG_SIZE, IMG_SIZE)
    ).numpy().squeeze()

    resized_heatmap = np.clip(
        resized_heatmap, 0, 1
    )

    colormap = plt.get_cmap("jet")

    colored_heatmap = colormap(
        resized_heatmap
    )[..., :3]

    # Stronger overlay for higher activation

    opacity = alpha * resized_heatmap[
        ..., np.newaxis
    ]

    overlay = (
        image * (1 - opacity)
        + colored_heatmap * opacity
    )

    overlay = np.clip(
        overlay, 0, 1
    )

    return resized_heatmap, overlay


# ==========================================
# 8. ANALYZE A SINGLE MRI IMAGE
# ==========================================

def analyze_image(
    model,
    grad_model,
    image_path
):

    original, image_batch = preprocess_image(
        image_path
    )

    probabilities = model(
        image_batch,
        training=False
    ).numpy()[0]

    predicted_index, tumor_score = (
        make_prediction(probabilities)
    )

    heatmap, reconstructed_probs = (
        generate_gradcam(
            model,
            grad_model,
            image_batch,
            predicted_index
        )
    )

    # Verify reconstructed inference path

    if not np.allclose(
        probabilities,
        reconstructed_probs,
        atol=1e-5,
        rtol=1e-4
    ):

        raise RuntimeError(
            "Reconstructed prediction does "
            "not match original model."
        )

    resized_heatmap, overlay = create_overlay(
        image_batch,
        heatmap
    )

    return {
        "original_image": original,

        "preprocessed_image":
            image_batch[0].numpy().astype(
                np.uint8
            ),

        "heatmap": resized_heatmap,

        "overlay": overlay,

        "predicted_class":
            CLASSES[predicted_index],

        "class_score": float(
            probabilities[predicted_index]
        ),

        "tumor_score": tumor_score,

        "class_scores": {
            category: float(probabilities[i])
            for i, category in enumerate(CLASSES)
        },

        "threshold": float(THRESHOLD),

        "heatmap_available": bool(
            np.max(heatmap) > 0
        ),

        "clinical_use": False
    }


# ==========================================
# 9. DISPLAY AND SAVE RESULTS
# ==========================================

def display_results(
    result,
    actual_class,
    image_path
):

    predicted_class = result["predicted_class"]

    correct = (
        predicted_class == actual_class
    )

    status = (
        "Correct Prediction"
        if correct
        else "Incorrect Prediction"
    )

    fig, axes = plt.subplots(
        1, 4,
        figsize=(17, 5)
    )

    axes[0].imshow(
        result["original_image"]
    )

    axes[0].set_title(
        "Original MRI"
    )

    axes[1].imshow(
        result["preprocessed_image"]
    )

    axes[1].set_title(
        "Preprocessed MRI"
    )

    axes[2].imshow(
        result["heatmap"],
        cmap="jet",
        vmin=0,
        vmax=1
    )

    axes[2].set_title(
        "Grad-CAM Heatmap"
    )

    axes[3].imshow(
        result["overlay"]
    )

    axes[3].set_title(
        "Grad-CAM Overlay"
    )

    for ax in axes:
        ax.axis("off")

    fig.suptitle(
        "BRAINVITA - Explainable AI\n"
        f"Actual: {DISPLAY_NAMES[actual_class]}"
        f" | Predicted: "
        f"{DISPLAY_NAMES[predicted_class]}"
        f" | {status}",
        fontsize=14
    )

    fig.text(
        0.5,
        0.075,

        f"Predicted class score: "
        f"{result['class_score'] * 100:.2f}%"
        f" | Combined tumor score: "
        f"{result['tumor_score'] * 100:.2f}%"
        f" | Threshold: {THRESHOLD:.2f}",

        ha="center",
        fontsize=11
    )

    fig.text(
        0.5,
        0.025,

        "Research prototype only. "
        "Heatmap is not tumor segmentation.",

        ha="center",
        fontsize=9
    )

    plt.tight_layout(
        rect=[0, 0.12, 1, 0.87]
    )

    output_name = (
        f"{actual_class}_{Path(image_path).stem}"
    )

    fig.savefig(
        RESULTS / f"{output_name}_gradcam.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.imsave(
        RESULTS / f"{output_name}_heatmap.png",
        result["heatmap"],
        cmap="jet",
        vmin=0,
        vmax=1
    )

    plt.imsave(
        RESULTS / f"{output_name}_overlay.png",
        result["overlay"]
    )

    # Save individual class scores

    summary = {
        "image": str(image_path),
        "actual_class": actual_class,
        "predicted_class": predicted_class,
        "correct": correct,

        "class_score":
            result["class_score"],

        "tumor_score":
            result["tumor_score"],

        "class_scores":
            result["class_scores"],

        "threshold":
            result["threshold"],

        "heatmap_available":
            result["heatmap_available"],

        "clinical_use": False
    }

    with open(
        RESULTS / f"{output_name}_analysis.json",
        "w"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    print("\n" + "=" * 60)

    print("Image:", Path(image_path).name)
    print("Actual class:", actual_class)
    print("Predicted class:", predicted_class)
    print("Status:", status)

    print(
        "Predicted class score:",
        f"{result['class_score'] * 100:.2f}%"
    )

    print(
        "Combined tumor score:",
        f"{result['tumor_score'] * 100:.2f}%"
    )

    print("\nIndividual class scores:")

    for category, score in (
        result["class_scores"].items()
    ):

        print(
            f"{category:15s}: "
            f"{score * 100:.2f}%"
        )

    print(
        "Heatmap available:",
        result["heatmap_available"]
    )

    print("Grad-CAM results saved!")


# ==========================================
# 10. TEST ALL FOUR CATEGORIES
# ==========================================

def main():

    print("\nBRAINVITA - Explainable AI")
    print("=" * 60)

    print("Model:", config["model_file"])
    print("Threshold:", round(THRESHOLD, 2))

    model = load_model()

    print("\nModel loaded successfully!")

    grad_model = build_gradcam_model(
        model
    )

    print("Grad-CAM model created successfully!")

    print("Target layer: top_conv")

    rng = np.random.default_rng(42)

    for category in CLASSES:

        folder = DATASET / category

        files = sorted([
            file for file in folder.iterdir()
            if file.is_file()
            and file.suffix.lower() in EXTENSIONS
        ])

        if not files:

            print(
                "No images found for:",
                category
            )

            continue

        image_path = files[
            int(rng.integers(len(files)))
        ]

        result = analyze_image(
            model,
            grad_model,
            image_path
        )

        display_results(
            result,
            category,
            image_path
        )

    print("\n" + "=" * 60)
    print("GRAD-CAM IMPLEMENTATION COMPLETED")
    print("=" * 60)

    print("\nResults saved to:")
    print(RESULTS)

    print("\nOriginal models remain unchanged.")

    print("\nOpen http://127.0.0.1:8988")

    print(
        "Press Ctrl+C when finished "
        "viewing graphs."
    )

    plt.show(block=True)


if __name__ == "__main__":
    main()
