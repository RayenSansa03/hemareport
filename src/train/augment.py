"""Colour / acquisition augmentation for v2 training images.

Deterministic: the same (key, seed) always gives the same image, so the
augmented training set is reproducible. Same number of examples as v1; each
image is perturbed once. Two independent parts:
  - scale: with probability `zoom_prob` the image is shrunk into the centre of the
    frame (`zoom_scale` range), because Raabin-WBC cells are smaller in the frame
    than BloodMNIST cells (v1 loses about 24 points at half size);
  - colour / blur / noise: with probability `p`.
"""
import zlib
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter


@dataclass(frozen=True)
class AugmentConfig:
    p: float = 0.8                             # colour / blur / noise
    zoom_prob: float = 0.7                     # scale (zoom-out)
    zoom_scale: tuple = (0.4, 1.0)             # fraction of the frame width kept by the image
    hue_deg: float = 30.0                      # rotation drawn in [-hue_deg, +hue_deg]
    saturation: tuple = (0.6, 1.4)
    brightness: tuple = (0.8, 1.2)
    contrast: tuple = (0.8, 1.2)
    blur_prob: float = 0.3
    blur_radius: tuple = (0.0, 1.0)
    noise_std: tuple = (0.0, 6.0)              # on the 0-255 scale


def zoom_out(img: Image.Image, scale: float) -> Image.Image:
    """Shrink the image into the centre of the frame, on the background colour of its border."""
    img = img.convert("RGB")
    if scale >= 1.0:
        return img.copy()
    width, height = img.size
    new_w, new_h = max(2, round(width * scale)), max(2, round(height * scale))
    arr = np.array(img)
    ring = max(1, min(width, height) // 28)
    border = np.concatenate([
        arr[:ring].reshape(-1, 3), arr[-ring:].reshape(-1, 3),
        arr[:, :ring].reshape(-1, 3), arr[:, -ring:].reshape(-1, 3),
    ])
    # background colour = median of the brightest 30 % of the border pixels (plasma, not red cells)
    luminance = border.mean(axis=1)
    fill = tuple(int(v) for v in np.median(border[luminance >= np.percentile(luminance, 70)], axis=0))
    canvas = Image.new("RGB", (width, height), fill)
    small = img.resize((new_w, new_h), Image.LANCZOS)
    # feathered edge so the paste border is not a hard cue
    feather = max(1, min(new_w, new_h) // 12)
    mask = Image.new("L", (new_w, new_h), 0)
    mask.paste(255, (feather, feather, new_w - feather, new_h - feather))
    mask = mask.filter(ImageFilter.GaussianBlur(feather / 2))
    canvas.paste(small, ((width - new_w) // 2, (height - new_h) // 2), mask)
    return canvas


def augment_image(img: Image.Image, key: str, seed: int, config: AugmentConfig = AugmentConfig()) -> Image.Image:
    """Return an RGB image of the same size: optional zoom-out, then optional colour / blur / noise."""
    img = img.convert("RGB")
    rng = np.random.default_rng([seed, zlib.crc32(key.encode("utf-8"))])
    # draw every random number up front, in a fixed order
    do_zoom = rng.random() < config.zoom_prob
    scale = rng.uniform(*config.zoom_scale)
    apply = rng.random() < config.p
    hue = rng.uniform(-config.hue_deg, config.hue_deg)
    sat = rng.uniform(*config.saturation)
    bright = rng.uniform(*config.brightness)
    contrast = rng.uniform(*config.contrast)
    blur = rng.random() < config.blur_prob
    radius = rng.uniform(*config.blur_radius)
    sigma = rng.uniform(*config.noise_std)
    noise = rng.normal(0.0, 1.0, size=(img.height, img.width, 3))
    if do_zoom:
        img = zoom_out(img, scale)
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
