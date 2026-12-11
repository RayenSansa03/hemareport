"""Fixed colour shifts used to diagnose stain sensitivity (not used for training).

Per-channel gains. This is a different parameterisation from the training
augmentation (hue / saturation / brightness / contrast) but not fully
independent of it: the sealed external test stays the primary evidence.
"""
import numpy as np
from PIL import Image

# (R, G, B) gains
SHIFT_PRESETS = {
    "warm": (1.10, 1.00, 0.85),
    "cool": (0.85, 1.00, 1.10),
    "magenta": (1.10, 0.85, 1.05),
}


def apply_shift(img: Image.Image, preset: str) -> Image.Image:
    """Multiply the RGB channels by the preset's gains, clip to 0-255."""
    if preset not in SHIFT_PRESETS:
        raise ValueError(f"Unknown shift preset '{preset}', choose from {sorted(SHIFT_PRESETS)}")
    arr = np.array(img.convert("RGB"), dtype=np.float32) * np.array(SHIFT_PRESETS[preset], dtype=np.float32)
    return Image.fromarray(np.clip(np.rint(arr), 0, 255).astype(np.uint8), "RGB")
