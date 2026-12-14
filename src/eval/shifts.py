"""Fixed image shifts used to diagnose domain sensitivity (not used for training).

Colour presets are per-channel gains. This is a different parameterisation from the
training augmentation (hue / saturation / brightness / contrast) but not fully
independent of it. Zoom-out presets shrink the image into the centre of the frame:
the cell looks smaller in the frame,
which is what Raabin-WBC looks like next to BloodMNIST. The border is filled with the
background colour of the original image's outer ring (a mirror fill would copy the cell).
The sealed external test stays the primary evidence.
"""
import numpy as np
from PIL import Image

from src.train.augment import zoom_out

# (R, G, B) gains
SHIFT_PRESETS = {
    "warm": (1.10, 1.00, 0.85),
    "cool": (0.85, 1.00, 1.10),
    "magenta": (1.10, 0.85, 1.05),
}

# fraction of the frame width that the original image occupies after the shift
ZOOM_PRESETS = {
    "zoomout70": 0.7,
    "zoomout50": 0.5,
}

ALL_SHIFTS = list(SHIFT_PRESETS) + list(ZOOM_PRESETS)


def apply_shift(img: Image.Image, preset: str) -> Image.Image:
    """Apply a named shift (colour gains or zoom-out) and return an RGB image of the same size."""
    img = img.convert("RGB")
    if preset in ZOOM_PRESETS:
        return zoom_out(img, ZOOM_PRESETS[preset])
    if preset not in SHIFT_PRESETS:
        raise ValueError(f"Unknown shift preset '{preset}', choose from {sorted(ALL_SHIFTS)}")
    arr = np.array(img, dtype=np.float32) * np.array(SHIFT_PRESETS[preset], dtype=np.float32)
    return Image.fromarray(np.clip(np.rint(arr), 0, 255).astype(np.uint8), "RGB")
