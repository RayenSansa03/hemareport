"""Colour / acquisition augmentation for v2 training images.

Deterministic: the same (key, seed) always gives the same image, so the
augmented training set is reproducible. Same number of examples as v1; each
image is perturbed once, with probability `config.p`.
"""
import zlib
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter


@dataclass(frozen=True)
class AugmentConfig:
    p: float = 0.8
    hue_deg: float = 20.0                      # rotation drawn in [-hue_deg, +hue_deg]
    saturation: tuple = (0.6, 1.4)
    brightness: tuple = (0.8, 1.2)
    contrast: tuple = (0.8, 1.2)
    blur_prob: float = 0.3
    blur_radius: tuple = (0.0, 1.0)
    noise_std: tuple = (0.0, 6.0)              # on the 0-255 scale


def augment_image(img: Image.Image, key: str, seed: int, config: AugmentConfig = AugmentConfig()) -> Image.Image:
    """Return an RGB image of the same size, perturbed with probability config.p."""
    img = img.convert("RGB")
    rng = np.random.default_rng([seed, zlib.crc32(key.encode("utf-8"))])
    # draw every random number up front, in a fixed order
    apply = rng.random() < config.p
    hue = rng.uniform(-config.hue_deg, config.hue_deg)
    sat = rng.uniform(*config.saturation)
    bright = rng.uniform(*config.brightness)
    contrast = rng.uniform(*config.contrast)
    blur = rng.random() < config.blur_prob
    radius = rng.uniform(*config.blur_radius)
    sigma = rng.uniform(*config.noise_std)
    noise = rng.normal(0.0, 1.0, size=(img.height, img.width, 3))
    if not apply:
        return img.copy()

    hsv = np.array(img.convert("HSV"), dtype=np.int16)
    hsv[..., 0] = (hsv[..., 0] + round(hue / 360.0 * 256)) % 256  # hue is circular
    out = Image.fromarray(hsv.astype(np.uint8), "HSV").convert("RGB")
    out = ImageEnhance.Color(out).enhance(sat)
    out = ImageEnhance.Brightness(out).enhance(bright)
    out = ImageEnhance.Contrast(out).enhance(contrast)
    if blur and radius > 0:
        out = out.filter(ImageFilter.GaussianBlur(radius))
    arr = np.array(out, dtype=np.float32) + noise * sigma
    return Image.fromarray(np.clip(np.rint(arr), 0, 255).astype(np.uint8), "RGB")
