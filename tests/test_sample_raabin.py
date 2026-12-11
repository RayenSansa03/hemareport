"""Tests for sampling external Raabin-WBC images from the downloaded Kaggle folder."""
import pytest

from src.data.sample_raabin import (
    existing_originals,
    find_test_a,
    sample_new,
    source_line,
)


def make_kaggle_tree(root, per_class=60):
    test_a = root / "archive" / "Test-A"
    for folder in ["Basophil", "Eosinophil", "Lymphocyte", "Monocyte", "Neutrophil", "Platelet"]:
        (test_a / folder).mkdir(parents=True)
        for i in range(per_class):
            (test_a / folder / f"img_{i:03d}.jpg").write_bytes(b"x")
    return test_a


def test_find_test_a(tmp_path):
    test_a = make_kaggle_tree(tmp_path)
    assert find_test_a(tmp_path) == test_a


def test_find_test_a_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        find_test_a(tmp_path)


def test_existing_originals_parsed_from_sources(tmp_path):
    csv = tmp_path / "sources.csv"
    csv.write_text(
        '"file","source_url"\n'
        '"basophil__01.jpg","https://k (Raabin-WBC Test-A/Basophil/img_003.jpg, CC-BY-NC 4.0 per preprint)"\n',
        encoding="utf-8",
    )
    assert existing_originals(csv) == {("basophil", "img_003.jpg")}


def test_sample_new_reaches_target_and_skips_existing(tmp_path):
    test_a = make_kaggle_tree(tmp_path)
    existing = {("basophil", "img_000.jpg"), ("basophil", "img_001.jpg")}
    counts = {"basophil": 2, "eosinophil": 0, "lymphocyte": 0, "monocyte": 0, "neutrophil": 0}
    picked = sample_new(test_a, existing, counts, target=50, seed=42)
    per_class = {}
    for label, path in picked:
        per_class.setdefault(label, []).append(path.name)
    assert {k: len(v) for k, v in per_class.items()} == {
        "basophil": 48, "eosinophil": 50, "lymphocyte": 50, "monocyte": 50, "neutrophil": 50,
    }
    assert "img_000.jpg" not in per_class["basophil"]
    assert "img_001.jpg" not in per_class["basophil"]
    assert all(len(set(v)) == len(v) for v in per_class.values())


def test_sample_new_is_deterministic(tmp_path):
    test_a = make_kaggle_tree(tmp_path)
    counts = dict.fromkeys(["basophil", "eosinophil", "lymphocyte", "monocyte", "neutrophil"], 0)
    a = sample_new(test_a, set(), counts, target=10, seed=42)
    b = sample_new(test_a, set(), counts, target=10, seed=42)
    assert a == b


def test_sample_new_not_enough_images(tmp_path):
    test_a = make_kaggle_tree(tmp_path, per_class=5)
    counts = dict.fromkeys(["basophil", "eosinophil", "lymphocyte", "monocyte", "neutrophil"], 0)
    with pytest.raises(ValueError, match="Basophil|basophil"):
        sample_new(test_a, set(), counts, target=50, seed=42)


def test_source_line_matches_existing_format():
    line = source_line("monocyte", "95-8-6-1_164_3.jpg")
    assert "Test-A/Monocyte/95-8-6-1_164_3.jpg" in line
    assert "CC-BY-NC 4.0" in line
