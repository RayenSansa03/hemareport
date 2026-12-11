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
from PIL import Image, ImageFilter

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


def _zoom_out(img: Image.Image, scale: float) -> Image.Image:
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


def apply_shift(img: Image.Image, preset: str) -> Image.Image:
    """Apply a named shift (colour gains or zoom-out) and return an RGB image of the same size."""
    img = img.convert("RGB")
    if preset in ZOOM_PRESETS:
        return _zoom_out(img, ZOOM_PRESETS[preset])
    if preset not in SHIFT_PRESETS:
        raise ValueError(f"Unknown shift preset '{preset}', choose from {sorted(ALL_SHIFTS)}")
    arr = np.array(img, dtype=np.float32) * np.array(SHIFT_PRESETS[preset], dtype=np.float32)
    return Image.fromarray(np.clip(np.rint(arr), 0, 255).astype(np.uint8), "RGB")
