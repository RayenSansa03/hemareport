"""Upload the external WBC test images to a PRIVATE Hugging Face dataset.

Reads data/external/<class>__<nn>.<png|jpg|jpeg> and data/external/sources.csv
(columns: file, source_url). Research/education only.
"""
import csv
import os
import sys
from collections import Counter
from pathlib import Path

from datasets import Dataset, Image
from dotenv import load_dotenv

REPO_ID = "rayensn/hemareport-external"
EXT_DIR = Path("data/external")
CLASSES = [
    "basophil", "eosinophil", "erythroblast", "immature granulocyte",
    "lymphocyte", "monocyte", "neutrophil", "platelet",
]
EXTS = {".png", ".jpg", ".jpeg"}


def main() -> None:
    load_dotenv()
    token = os.environ.get("HF_TOKEN")
    if not token:
        sys.exit("HF_TOKEN missing in .env")

    sources = {}
    csv_path = EXT_DIR / "sources.csv"
    if csv_path.exists():
        with open(csv_path, encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                sources[row["file"].strip()] = row["source_url"].strip()

    rows = {"image": [], "label": [], "file": [], "source_url": []}
    for path in sorted(EXT_DIR.iterdir()):
        if path.suffix.lower() not in EXTS:
            continue
        label = path.stem.split("__")[0].replace("_", " ")
        if label not in CLASSES:
            sys.exit(f"Unknown class '{label}' in file {path.name}")
        rows["image"].append(str(path))
        rows["label"].append(label)
        rows["file"].append(path.name)
        rows["source_url"].append(sources.get(path.name, ""))

    if not rows["file"]:
        sys.exit("No images found in data/external")

    counts = Counter(rows["label"])
    for c in CLASSES:
        print(f"{c:22s} {counts.get(c, 0)}")
    missing = [f for f, s in zip(rows["file"], rows["source_url"]) if not s]
    if missing:
        print("WARNING: no source_url for:", missing)

    ds = Dataset.from_dict(rows).cast_column("image", Image())
    ds.push_to_hub(REPO_ID, private=True, token=token)
    print(f"Pushed {len(ds)} images to {REPO_ID} (private)")


if __name__ == "__main__":
    main()