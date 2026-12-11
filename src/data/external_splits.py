"""Split the external (Raabin-WBC) images into a calibration part and a sealed test part.

Usage (from the repo root):  python -m src.data.external_splits
Reads data/external/<class>__<nn>.<png|jpg|jpeg> (and sources.csv), writes
data/splits/external.csv with columns file,label,part (part = calib or test).

calib: used only to choose the abstention threshold. test: sealed, never used
to choose anything. Neither part is ever used for training.
"""
import csv
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
EXT_DIR = ROOT / "data" / "external"
OUT_PATH = ROOT / "data" / "splits" / "external.csv"

# Raabin-WBC has no erythroblast, immature granulocyte or platelet source
EXTERNAL_CLASSES = ["basophil", "eosinophil", "lymphocyte", "monocyte", "neutrophil"]
_EXTS = {".png", ".jpg", ".jpeg"}


def list_external_files(ext_dir: Path) -> list:
    """(file name, label) for every image named <class>__<nn>.<ext> in a folder."""
    items = []
    for path in sorted(Path(ext_dir).iterdir()):
        if path.suffix.lower() not in _EXTS:
            continue
        label = path.stem.split("__")[0].replace(" ", "_")
        items.append((path.name, label))
    return items


def make_external_splits(items: list, calib_fraction: float = 0.4, seed: int = 42) -> pd.DataFrame:
    """Per-class seeded split into 'calib' and 'test'. Returns columns file,label,part."""
    unknown = sorted({label for _, label in items if label not in EXTERNAL_CLASSES})
    if unknown:
        raise ValueError(f"Classes not allowed in the external set: {unknown}")

    by_class = {}
    for file, label in items:
        by_class.setdefault(label, []).append(file)

    rng = np.random.default_rng(seed)
    rows = []
    for label in EXTERNAL_CLASSES:  # fixed order keeps the result deterministic
        files = sorted(by_class.get(label, []))
        if not files:
            continue
        if len(files) < 2:
            raise ValueError(f"Class '{label}' needs at least 2 images, found {len(files)}")
        n_calib = min(max(round(calib_fraction * len(files)), 1), len(files) - 1)
        calib = set(rng.permutation(files)[:n_calib])
        for file in files:
            rows.append({"file": file, "label": label, "part": "calib" if file in calib else "test"})
    return pd.DataFrame(rows, columns=["file", "label", "part"])


def find_duplicate_sources(sources_csv: Path) -> list:
    """source_url values that appear more than once in sources.csv."""
    with open(sources_csv, encoding="utf-8-sig", newline="") as f:
        counts = Counter(row["source_url"].strip() for row in csv.DictReader(f))
    return [url for url, n in counts.items() if url and n > 1]


def main() -> None:
    sources = EXT_DIR / "sources.csv"
    if sources.exists():
        duplicates = find_duplicate_sources(sources)
        if duplicates:
            sys.exit(f"Duplicate source_url in sources.csv (same image twice?): {duplicates}")
    df = make_external_splits(list_external_files(EXT_DIR))
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_PATH, index=False)
    print(df.groupby(["label", "part"]).size().unstack(fill_value=0))
    print(f"{len(df)} images -> {OUT_PATH}")


if __name__ == "__main__":
    main()
