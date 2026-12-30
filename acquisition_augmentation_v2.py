"""BRAINVITA: resolution-aware training augmentation, V2."""
import cv2
import numpy as np
import acquisition_augmentation_v1 as v1
from preprocessing import preprocess_image

EXPERIMENTS = list(v1.EXPERIMENTS)
CONFIG = dict(v1.CONFIG)
CONFIG.update(low_resolution_cutoff=256, low_resolution_range=(0.90, 0.98),
              low_blur_sigma=(0.25, 0.40), effective_resolution_floor=224)


def degrade_resolution(image, rng):
    h, w = image.shape
    longest = max(h, w)
    if longest <= CONFIG['low_resolution_cutoff']:
        lo, hi = CONFIG['low_resolution_range']
    else:
        lo, hi = CONFIG['resolution_range']
        lo = max(lo, CONFIG['effective_resolution_floor'] / longest)
        hi = max(lo, hi)
    scale = rng.uniform(lo, hi)
    small = cv2.resize(image, (max(1, round(w*scale)), max(1, round(h*scale))),
                       interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def gaussian_blur(image, rng):
    bounds = CONFIG['low_blur_sigma'] if max(image.shape) <= CONFIG['low_resolution_cutoff'] else CONFIG['blur_sigma']
    sigma = rng.uniform(*bounds)
    return cv2.GaussianBlur(image, (5, 5), sigmaX=sigma, sigmaY=sigma)


def augment_acquisition(image, rng):
    output = image.copy()
    # Separate local streams keep noise and JPEG selection independent of spatial choices.
    streams = [np.random.default_rng(int(s)) for s in rng.integers(0, 2**63, size=3, dtype=np.int64)]
    spatial, noise, jpeg = streams
    p = spatial.random()
    if p < CONFIG['resolution_probability']:
        output = degrade_resolution(output, spatial)
    elif p < CONFIG['resolution_probability'] + CONFIG['blur_probability']:
        output = gaussian_blur(output, spatial)
    if noise.random() < CONFIG['noise_probability']:
        output = v1.gaussian_noise(output, noise)
    if jpeg.random() < CONFIG['jpeg_probability']:
        output = v1.jpeg_compression(output, jpeg)
    return output


def prepare_augmented_input(image, experiment, seed, training=False):
    v1.validate_image(image)
    if experiment not in EXPERIMENTS:
        raise ValueError(f'Unknown experiment: {experiment}')
    a, b = np.random.SeedSequence(seed).spawn(2)
    output = image.copy()
    if training and experiment in ('E1_Resolution', 'E3_Combined'):
        output = augment_acquisition(output, np.random.default_rng(a))
    output = preprocess_image(output, pipeline='P2_Normalization')
    if training and experiment in ('E2_Intensity', 'E3_Combined'):
        output = v1.augment_intensity(output, np.random.default_rng(b))
    rgb = cv2.cvtColor(output, cv2.COLOR_GRAY2RGB).astype(np.float32)
    if rgb.shape != (224, 224, 3) or not np.isfinite(rgb).all() or rgb.min() < 0 or rgb.max() > 255:
        raise RuntimeError('Invalid model input')
    return rgb
