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


# ---- zoom-out diagnostic: the cell gets smaller in the frame, like Raabin vs BloodMNIST ----
from src.eval.shifts import ALL_SHIFTS, ZOOM_PRESETS  # noqa: E402


def ramp(size=224) -> Image.Image:
    row = np.linspace(0, 255, size).astype(np.uint8)
    return Image.fromarray(np.tile(row, (size, 1))[..., None].repeat(3, axis=2), "RGB")


def test_all_shifts_lists_colour_and_zoom_presets():
    assert set(ALL_SHIFTS) == {"warm", "cool", "magenta", "zoomout70", "zoomout50"}
    assert set(ZOOM_PRESETS) == {"zoomout70", "zoomout50"}


def test_zoomout_keeps_size_and_mode():
    for preset in ZOOM_PRESETS:
        out = apply_shift(ramp(), preset)
        assert out.size == (224, 224) and out.mode == "RGB"


def test_zoomout50_shrinks_content_into_the_centre():
    out = np.array(apply_shift(ramp(), "zoomout50"))[112, :, 0].astype(int)
    # the shrunken image occupies columns 56..167: it still goes from dark to bright
    assert out[75] < 60 and out[150] > 190  # inside the feathered edge
    assert out[75] < out[110] < out[150]
    assert abs(out[10] - out[215]) <= 3 and out[10] > 150  # outside: one flat bright background, no mirrored copies


def test_zoomout_odd_and_tiny_sizes():
    tiny = Image.new("RGB", (15, 15), (10, 20, 30))
    for preset in ZOOM_PRESETS:
        assert apply_shift(tiny, preset).size == (15, 15)


def test_zoomout_uniform_image_stays_uniform():
    arr = np.array(apply_shift(Image.new("RGB", (64, 64), (200, 100, 50)), "zoomout70"))
    assert (arr == np.array([200, 100, 50])).all()
