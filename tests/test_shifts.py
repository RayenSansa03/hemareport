import numpy as np
import pytest
from PIL import Image

from src.eval.shifts import SHIFT_PRESETS, apply_shift


def gray(value=128) -> Image.Image:
    return Image.new("RGB", (16, 16), (value, value, value))


def test_warm_raises_red_lowers_blue():
    arr = np.array(apply_shift(gray(), "warm")).astype(float)
    assert arr[..., 0].mean() > 128
    assert arr[..., 2].mean() < 128


def test_cool_is_opposite_of_warm():
    arr = np.array(apply_shift(gray(), "cool")).astype(float)
    assert arr[..., 0].mean() < 128
    assert arr[..., 2].mean() > 128


def test_unknown_preset_raises():
    with pytest.raises(ValueError, match="sepia"):
        apply_shift(gray(), "sepia")


def test_clipping_and_mode():
    out = apply_shift(gray(250), "warm")
    arr = np.array(out)
    assert arr.dtype == np.uint8 and arr.max() <= 255
    assert out.mode == "RGB" and out.size == (16, 16)


def test_presets_are_the_three_spec_ones():
    assert set(SHIFT_PRESETS) == {"warm", "cool", "magenta"}
