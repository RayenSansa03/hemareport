"""Push the 400 test images (private) to the Hub so Kaggle can evaluate on them.

Usage (from the repo root):
  python -m src.data.push_test_set

Columns: image, idx, label, teacher_ref (True for the 160 images that have a teacher report).
"""
import os
from collections import Counter
from pathlib import Path

import pandas as pd
from datasets import Dataset, DatasetDict, Image, load_dataset
from dotenv import load_dotenv
from huggingface_hub import HfApi

from src.data.images import image_path

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    load_dotenv(ROOT / ".env")
    token = os.environ["HF_TOKEN"]
    user = HfApi(token=token).whoami()["name"]
    repo_id = f"{user}/hemareport-test"

    table = pd.read_csv(ROOT / "data" / "splits" / "test.csv")
    rows = []
    for row in table.itertuples():
        path = image_path("test", int(row.idx))
        if not Path(path).exists():
            raise FileNotFoundError(f"Missing image: {path} (run python -m src.data.images)")
        rows.append({
            "image": str(path),
            "idx": int(row.idx),
            "label": row.label,
            "teacher_ref": bool(row.teacher_ref),
        })

    dataset = Dataset.from_list(rows).cast_column("image", Image())
    DatasetDict({"test": dataset}).push_to_hub(repo_id, private=True, token=token)
    print("pushed (private):", repo_id)

    check = load_dataset(repo_id, token=token)["test"]
    print("rows:", len(check), "| with teacher reference:", sum(check["teacher_ref"]))
    print(Counter(check["label"]))


if __name__ == "__main__":
    main()
