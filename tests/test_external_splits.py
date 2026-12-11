"""Tests for the external (Raabin-WBC) calibration / sealed-test split."""
import pandas as pd
import pytest

from src.data.external_splits import (
    EXTERNAL_CLASSES,
    find_duplicate_sources,
    list_external_files,
    make_external_splits,
)


def make_items(per_class: int = 50) -> list:
    return [(f"{cls}__{i:02d}.jpg", cls) for cls in EXTERNAL_CLASSES for i in range(1, per_class + 1)]


def test_parts_are_disjoint_and_cover_everything():
    items = make_items()
    df = make_external_splits(items)
    calib = set(df[df.part == "calib"].file)
    test = set(df[df.part == "test"].file)
    assert calib.isdisjoint(test)
    assert calib | test == {file for file, _ in items}
    assert len(df) == len(items)


def test_per_class_counts():
    df = make_external_splits(make_items(50))
    counts = df.groupby(["label", "part"]).size()
    for cls in EXTERNAL_CLASSES:
        assert counts[(cls, "calib")] == 20
        assert counts[(cls, "test")] == 30


def test_deterministic():
    items = make_items()
    a = make_external_splits(items, seed=42)
    b = make_external_splits(items, seed=42)
    c = make_external_splits(items, seed=7)
    pd.testing.assert_frame_equal(a, b)
    assert set(a[a.part == "calib"].file) != set(c[c.part == "calib"].file)


def test_unknown_class_rejected():
    with pytest.raises(ValueError, match="platelet"):
        make_external_splits([("platelet__01.png", "platelet")])


def test_tiny_class():
    items = [("basophil__01.jpg", "basophil"), ("basophil__02.jpg", "basophil")]
    df = make_external_splits(items)
    assert (df.part == "calib").sum() == 1
    assert (df.part == "test").sum() == 1
    with pytest.raises(ValueError, match="basophil"):
        make_external_splits([("basophil__01.jpg", "basophil")])


def test_duplicate_sources(tmp_path):
    path = tmp_path / "sources.csv"
    path.write_text(
        "file,source_url\na.jpg,http://x/1\nb.jpg,http://x/1\nc.jpg,http://x/2\n",
        encoding="utf-8",
    )
    assert find_duplicate_sources(path) == ["http://x/1"]


def test_list_external_files(tmp_path):
    (tmp_path / "immature_granulocyte__01.png").write_bytes(b"")
    (tmp_path / "monocyte__02.jpeg").write_bytes(b"")
    (tmp_path / "sources.csv").write_text("file,source_url\n", encoding="utf-8")
    items = list_external_files(tmp_path)
    assert ("monocyte__02.jpeg", "monocyte") in items
    assert ("immature_granulocyte__01.png", "immature_granulocyte") in items
    assert len(items) == 2
