
from pathlib import Path

import cv2
import numpy as np


# ==================================================
# 1. CONFIGURATION
# ==================================================

IMAGE_SIZE = 224

CLASSES = [
    "glioma",
    "meningioma",
    "notumor",
    "pituitary"
]

PIPELINES = [
    "P1_Resize",
    "P2_Normalization",
    "P3_CLAHE"
]

CLASS_TO_INDEX = {
    label: index
    for index, label in enumerate(CLASSES)
}


# ==================================================
# 2. ASPECT-RATIO PRESERVING RESIZE
# ==================================================

def standard_resize(image):

    h, w = image.shape

    scale = IMAGE_SIZE / max(h, w)

    new_w = max(1, round(w * scale))
    new_h = max(1, round(h * scale))

    interpolation = (
        cv2.INTER_AREA
        if scale < 1
        else cv2.INTER_LINEAR
    )

    resized = cv2.resize(
        image,
        (new_w, new_h),
        interpolation=interpolation
    )

    canvas = np.zeros(
        (IMAGE_SIZE, IMAGE_SIZE),
        dtype=np.uint8
    )

    x = (IMAGE_SIZE - new_w) // 2
    y = (IMAGE_SIZE - new_h) // 2

    canvas[
        y:y + new_h,
        x:x + new_w
    ] = resized

    return canvas


# ==================================================
# 3. PERCENTILE INTENSITY NORMALIZATION
# ==================================================

def normalize_intensity(image):

    foreground = image[image > 0]

    if foreground.size == 0:
        return image.copy()

    low, high = np.percentile(
        foreground,
        [1, 99]
    )

    if high <= low:
        return image.copy()

    normalized = (
        image.astype(np.float32) - low
    ) / (high - low)

    normalized = np.clip(
        normalized, 0, 1
    )

    normalized = (
        normalized * 255
    ).astype(np.uint8)

    normalized[image == 0] = 0

    return normalized


# ==================================================
# 4. CLAHE
# ==================================================

def apply_clahe(image):

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    enhanced = clahe.apply(image)

    enhanced[image == 0] = 0

    return enhanced


# ==================================================
# 5. SELECT PREPROCESSING PIPELINE
# ==================================================

def preprocess_image(
    image,
    pipeline="P2_Normalization"
):

    if pipeline not in PIPELINES:
        raise ValueError(
            f"Unknown pipeline: {pipeline}"
        )

    if image is None or image.size == 0:
        raise ValueError("Empty image")

    if image.ndim != 2:
        raise ValueError(
            "Expected a grayscale image"
        )

    if image.dtype != np.uint8:
        raise ValueError(
            "Expected uint8 image"
        )

    resized = standard_resize(image)

    if pipeline == "P1_Resize":
        return resized

    normalized = normalize_intensity(
        resized
    )

    if pipeline == "P2_Normalization":
        return normalized

    return apply_clahe(normalized)


# ==================================================
# 6. PREPARE EFFICIENTNET INPUT
# ==================================================

def prepare_model_input(
    image,
    pipeline="P2_Normalization"
):

    processed = preprocess_image(
        image,
        pipeline
    )

    rgb = cv2.cvtColor(
        processed,
        cv2.COLOR_GRAY2RGB
    )

    return rgb.astype(np.float32)


# ==================================================
# 7. LOAD IMAGE FROM FILE
# ==================================================

def load_image(
    path,
    pipeline="P2_Normalization"
):

    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(path)

    image = cv2.imread(
        str(path),
        cv2.IMREAD_GRAYSCALE
    )

    if image is None:
        raise RuntimeError(
            f"Unreadable image: {path}"
        )

    return prepare_model_input(
        image,
        pipeline
    )
