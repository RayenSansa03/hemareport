import numpy as np
import pytest
from PIL import Image

from src.train.augment import AugmentConfig, augment_image, zoom_out


def textured(size=224, seed=0) -> Image.Image:
    rng = np.random.default_rng(seed)
    base = rng.integers(40, 215, size=(size, size, 3), dtype=np.uint8)
    return Image.fromarray(base, "RGB")


def test_same_key_same_output():
    img = textured()
    a = augment_image(img, key="12:en", seed=42, config=AugmentConfig(p=1.0))
    b = augment_image(img, key="12:en", seed=42, config=AugmentConfig(p=1.0))
    assert np.array_equal(np.array(a), np.array(b))


def test_different_key_different_output():
    img = textured()
    cfg = AugmentConfig(p=1.0)
    a = augment_image(img, key="12:en", seed=42, config=cfg)
    b = augment_image(img, key="12:fr", seed=42, config=cfg)
    assert not np.array_equal(np.array(a), np.array(b))


def test_seed_changes_output():
    img = textured()
    cfg = AugmentConfig(p=1.0)
    a = augment_image(img, key="k", seed=1, config=cfg)
    b = augment_image(img, key="k", seed=2, config=cfg)
    assert not np.array_equal(np.array(a), np.array(b))


def test_p_zero_is_identity():
    img = textured()
    out = augment_image(img, key="k", seed=42, config=AugmentConfig(p=0.0, zoom_prob=0.0))
    assert np.array_equal(np.array(out), np.array(img))


def test_size_and_mode_preserved():
    img = textured(size=224)
    out = augment_image(img, key="k", seed=42, config=AugmentConfig(p=1.0))
    assert out.size == (224, 224)
    assert out.mode == "RGB"


def test_input_not_modified():
    img = textured()
    before = np.array(img).copy()
    augment_image(img, key="k", seed=42, config=AugmentConfig(p=1.0))
    assert np.array_equal(np.array(img), before)


@pytest.mark.parametrize("value", [0, 255])
def test_no_overflow_on_extremes(value):
    img = Image.new("RGB", (64, 64), (value, value, value))
    for seed in range(20):
        out = np.array(augment_image(img, key=str(seed), seed=seed, config=AugmentConfig(p=1.0)))
        assert out.dtype == np.uint8
        assert out.shape == (64, 64, 3)


def test_non_rgb_input_is_converted():
    gray = Image.new("L", (32, 32), 128)
    out = augment_image(gray, key="k", seed=1, config=AugmentConfig(p=1.0))
    assert out.mode == "RGB"


# ---- zoom-out (scale) augmentation ----
def test_zoom_out_scale_one_is_identity():
    img = textured()
    assert np.array_equal(np.array(zoom_out(img, 1.0)), np.array(img))


def test_zoom_out_matches_augment_when_scale_is_fixed():
    img = textured()
    cfg = AugmentConfig(p=0.0, zoom_prob=1.0, zoom_scale=(0.5, 0.5))
    assert np.array_equal(np.array(augment_image(img, key="k", seed=1, config=cfg)),
                          np.array(zoom_out(img, 0.5)))


def test_zoom_prob_zero_never_zooms():
    img = textured()
    cfg = AugmentConfig(p=0.0, zoom_prob=0.0)
    for i in range(10):
        assert np.array_equal(np.array(augment_image(img, key=str(i), seed=1, config=cfg)), np.array(img))


def test_zoom_scales_vary_between_images():
    img = textured(size=100)
    cfg = AugmentConfig(p=0.0, zoom_prob=1.0, zoom_scale=(0.4, 1.0))
    outs = {augment_image(img, key=str(i), seed=3, config=cfg).tobytes() for i in range(20)}
    assert len(outs) > 5  # different scales give different images


def test_defaults_match_the_design():
    cfg = AugmentConfig()
    assert cfg.zoom_prob == 0.7 and cfg.zoom_scale == (0.4, 1.0) and cfg.hue_deg == 30.0
