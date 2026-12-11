"""Draw random Raabin-WBC images from the downloaded Kaggle dataset into data/external.

Usage (from the repo root), after downloading and unzipping
https://www.kaggle.com/datasets/masoudnickparvar/white-blood-cells-dataset :
  python -m src.data.sample_raabin --root "C:/path/to/unzipped/folder" --dry-run
  python -m src.data.sample_raabin --root "C:/path/to/unzipped/folder"

Draws images from Test-A, seed 42, up to --target per class (default 50), skipping
images already in data/external. Copies them as <class>__<nn>.<ext> and appends a
row to data/external/sources.csv. Research/education only (CC BY-NC 4.0): the
images stay in the git-ignored data/external folder and the private HF dataset.
"""
import argparse
import csv
import re
import shutil
from pathlib import Path

import numpy as np

from src.data.external_splits import EXTERNAL_CLASSES, list_external_files

ROOT = Path(__file__).resolve().parents[2]
EXT_DIR = ROOT / "data" / "external"
KAGGLE_URL = "https://www.kaggle.com/datasets/masoudnickparvar/white-blood-cells-dataset"
_ORIGINAL_RE = re.compile(r"Test-A/([A-Za-z]+)/([^,\s)]+)")
_IMAGE_EXTS = {".png", ".jpg", ".jpeg"}


def find_test_a(root: Path) -> Path:
    """The Test-A folder somewhere under the unzipped dataset."""
    for path in Path(root).rglob("Test-A"):
        if path.is_dir():
            return path
    raise FileNotFoundError(f"No 'Test-A' folder found under {root}")


def existing_originals(sources_csv: Path) -> set:
    """(class, original file name) already used, parsed from sources.csv."""
    found = set()
    if not Path(sources_csv).exists():
        return found
    with open(sources_csv, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            match = _ORIGINAL_RE.search(row["source_url"])
            if match:
                found.add((match.group(1).lower(), match.group(2)))
    return found


def sample_new(test_a: Path, existing: set, counts: dict, target: int = 50, seed: int = 42) -> list:
    """List of (class, source path) to add so each class reaches `target` images."""
    rng = np.random.default_rng(seed)
    picked = []
    for label in EXTERNAL_CLASSES:
        need = target - counts.get(label, 0)
        if need <= 0:
            continue
        folder = Path(test_a) / label.capitalize()
        candidates = sorted(
            p for p in folder.iterdir()
            if p.suffix.lower() in _IMAGE_EXTS and (label, p.name) not in existing
        )
        if len(candidates) < need:
            raise ValueError(f"Class '{label}': need {need} new images, only {len(candidates)} available")
        for index in sorted(rng.choice(len(candidates), size=need, replace=False)):
            picked.append((label, candidates[index]))
    return picked


def source_line(label: str, original_name: str) -> str:
    return f"{KAGGLE_URL} (Raabin-WBC Test-A/{label.capitalize()}/{original_name}, CC-BY-NC 4.0 per preprint)"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True, help="unzipped Kaggle dataset folder")
    parser.add_argument("--target", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true", help="only print what would be copied")
    args = parser.parse_args()

    EXT_DIR.mkdir(parents=True, exist_ok=True)
    sources_csv = EXT_DIR / "sources.csv"
    items = list_external_files(EXT_DIR)
    counts = {label: sum(1 for _, l in items if l == label) for label in EXTERNAL_CLASSES}
    next_number = {
        label: 1 + max([int(Path(f).stem.split("__")[1]) for f, l in items if l == label] or [0])
        for label in EXTERNAL_CLASSES
    }

    picked = sample_new(find_test_a(args.root), existing_originals(sources_csv), counts, args.target, args.seed)
    print("current:", counts)
    print(f"to add: {len(picked)} images")
    if args.dry_run:
        return

    new_file = not sources_csv.exists()
    with open(sources_csv, "a", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, quoting=csv.QUOTE_ALL)
        if new_file:
            writer.writerow(["file", "source_url"])
        for label, path in picked:
            name = f"{label}__{next_number[label]:02d}{path.suffix.lower()}"
            next_number[label] += 1
            shutil.copyfile(path, EXT_DIR / name)
            writer.writerow([name, source_line(label, path.name)])
    print(f"copied {len(picked)} images into {EXT_DIR} and updated sources.csv")


if __name__ == "__main__":
    main()
