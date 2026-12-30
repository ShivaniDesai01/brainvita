"""
BRAINVITA
Phase 30 - Acquisition Robustness

Training-only acquisition augmentation.

No dataset modification.
No model training.
No TensorFlow dependency.
"""

import cv2
import numpy as np

from preprocessing import preprocess_image


# ==================================================
# 1. CONFIGURATION
# ==================================================

EXPERIMENTS = [
    "E0_Baseline",
    "E1_Resolution",
    "E2_Intensity",
    "E3_Combined"
]

CONFIG = {
    "resolution_probability": 0.35,
    "resolution_range": (0.50, 0.85),

    "blur_probability": 0.15,
    "blur_sigma": (0.4, 0.9),

    "noise_probability": 0.15,
    "noise_sigma": (1.0, 4.0),

    "jpeg_probability": 0.15,
    "jpeg_quality": (65, 95),

    "gamma_probability": 0.35,
    "gamma_range": (0.80, 1.25),

    "contrast_probability": 0.25,
    "contrast_range": (0.85, 1.15)
}


# ==================================================
# 2. INPUT VALIDATION
# ==================================================

def validate_image(image):

    if not isinstance(image, np.ndarray):
        raise TypeError("Expected NumPy array")

    if image.ndim != 2:
        raise ValueError("Expected grayscale image")

    if image.dtype != np.uint8:
        raise ValueError("Expected uint8 image")

    if image.size == 0:
        raise ValueError("Empty image")


# ==================================================
# 3. RESOLUTION DEGRADATION
# ==================================================

def degrade_resolution(image, rng):

    h, w = image.shape

    scale = rng.uniform(
        *CONFIG["resolution_range"]
    )

    new_w = max(1, round(w * scale))
    new_h = max(1, round(h * scale))

    small = cv2.resize(
        image,
        (new_w, new_h),
        interpolation=cv2.INTER_AREA
    )

    restored = cv2.resize(
        small,
        (w, h),
        interpolation=cv2.INTER_LINEAR
    )

    return restored


# ==================================================
# 4. MILD GAUSSIAN BLUR
# ==================================================

def gaussian_blur(image, rng):

    sigma = rng.uniform(
        *CONFIG["blur_sigma"]
    )

    return cv2.GaussianBlur(
        image,
        (5, 5),
        sigmaX=sigma,
        sigmaY=sigma
    )


# ==================================================
# 5. GAUSSIAN NOISE
# ==================================================

def gaussian_noise(image, rng):

    sigma = rng.uniform(
        *CONFIG["noise_sigma"]
    )

    noise = rng.normal(
        0,
        sigma,
        image.shape
    ).astype(np.float32)

    output = image.astype(np.float32) + noise

    output = np.clip(
        output,
        0,
        255
    ).astype(np.uint8)

    output[image == 0] = 0

    return output


# ==================================================
# 6. JPEG COMPRESSION
# ==================================================

def jpeg_compression(image, rng):

    low, high = CONFIG["jpeg_quality"]

    quality = int(
        rng.integers(low, high + 1)
    )

    success, encoded = cv2.imencode(
        ".jpg",
        image,
        [cv2.IMWRITE_JPEG_QUALITY, quality]
    )

    if not success:
        raise RuntimeError("JPEG encoding failed")

    decoded = cv2.imdecode(
        encoded,
        cv2.IMREAD_GRAYSCALE
    )

    if decoded is None:
        raise RuntimeError("JPEG decoding failed")

    return decoded


# ==================================================
# 7. GAMMA CORRECTION
# ==================================================

def gamma_correction(image, rng):

    gamma = rng.uniform(
        *CONFIG["gamma_range"]
    )

    normalized = (
        image.astype(np.float32) / 255.0
    )

    corrected = np.power(
        normalized,
        gamma
    )

    output = np.clip(
        corrected * 255.0,
        0,
        255
    ).astype(np.uint8)

    output[image == 0] = 0

    return output


# ==================================================
# 8. CONTRAST VARIATION
# ==================================================

def contrast_variation(image, rng):

    foreground = image[image > 0]

    if foreground.size == 0:
        return image.copy()

    factor = rng.uniform(
        *CONFIG["contrast_range"]
    )

    mean = float(np.mean(foreground))

    output = (
        image.astype(np.float32) - mean
    ) * factor + mean

    output = np.clip(
        output,
        0,
        255
    ).astype(np.uint8)

    output[image == 0] = 0

    return output


# ==================================================
# 9. PRE-PREPROCESSING AUGMENTATION
# ==================================================

def augment_acquisition(image, rng):

    output = image.copy()

    if rng.random() < CONFIG["resolution_probability"]:
        output = degrade_resolution(output, rng)

    if rng.random() < CONFIG["blur_probability"]:
        output = gaussian_blur(output, rng)

    if rng.random() < CONFIG["noise_probability"]:
        output = gaussian_noise(output, rng)

    if rng.random() < CONFIG["jpeg_probability"]:
        output = jpeg_compression(output, rng)

    return output


# ==================================================
# 10. POST-PREPROCESSING AUGMENTATION
# ==================================================

def augment_intensity(image, rng):

    output = image.copy()

    if rng.random() < CONFIG["gamma_probability"]:
        output = gamma_correction(output, rng)

    if rng.random() < CONFIG["contrast_probability"]:
        output = contrast_variation(output, rng)

    return output


# ==================================================
# 11. COMPLETE AUGMENTATION PIPELINE
# ==================================================

def prepare_augmented_input(
    image,
    experiment,
    seed,
    training=False
):

    validate_image(image)

    if experiment not in EXPERIMENTS:
        raise ValueError(
            f"Unknown experiment: {experiment}"
        )

    # Independent random streams for reproducibility

    seed_sequence = np.random.SeedSequence(seed)

    acquisition_seed, intensity_seed = (
        seed_sequence.spawn(2)
    )

    acquisition_rng = np.random.default_rng(
        acquisition_seed
    )

    intensity_rng = np.random.default_rng(
        intensity_seed
    )

    output = image.copy()

    # Acquisition augmentation

    if training and experiment in (
        "E1_Resolution",
        "E3_Combined"
    ):

        output = augment_acquisition(
            output,
            acquisition_rng
        )

    # Existing P2 preprocessing

    output = preprocess_image(
        output,
        pipeline="P2_Normalization"
    )

    # Intensity augmentation

    if training and experiment in (
        "E2_Intensity",
        "E3_Combined"
    ):

        output = augment_intensity(
            output,
            intensity_rng
        )

    # EfficientNet input preparation

    rgb = cv2.cvtColor(
        output,
        cv2.COLOR_GRAY2RGB
    )

    rgb = rgb.astype(np.float32)

    if rgb.shape != (224, 224, 3):
        raise RuntimeError(
            f"Invalid output shape: {rgb.shape}"
        )

    if not np.isfinite(rgb).all():
        raise RuntimeError(
            "Non-finite output detected"
        )

    if rgb.min() < 0 or rgb.max() > 255:
        raise RuntimeError(
            "Invalid pixel range"
        )

    return rgb