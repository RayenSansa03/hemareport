"""Build the balanced BloodMNIST subsets (seed 42).

Usage (from the repo root):  python -m src.data.make_splits
Outputs: data/splits/{train,val,test}.csv  (columns: split, idx, label)
         test.csv also has 'teacher_ref' (1 = the 20 images per class that
         will get a teacher report, used as BERTScore reference).
"""
from pathlib import Path

import numpy as np
import pandas as pd
from medmnist import INFO, BloodMNIST

from src.common import CLASSES

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
OUT_DIR = ROOT / "data" / "splits"

SEED = 42
N_PER_CLASS = {"train": 150, "val": 10, "test": 50}
N_TEACHER_REF_PER_CLASS = 20
OFFICIAL_SIZES = {"train": 11959, "val": 1712, "test": 3421}


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1) Download once. `root` must already exist.
    BloodMNIST(split="test", download=True, size=224, root=str(RAW_DIR))
    npz_path = next(RAW_DIR.glob("bloodmnist*224*.npz"))
    print("File:", npz_path, f"({npz_path.stat().st_size / 1e6:.0f} MB)")
    npz = np.load(npz_path)  # lazy: only the keys we read are loaded

    # 2) Check the class order against the official mapping
    official_labels = INFO["bloodmnist"]["label"]
    print("Official labels:", official_labels)
    keywords = ["basop", "eosin", "eryth", "immat", "lymph", "monoc", "neutr", "plate"]
    for i, keyword in enumerate(keywords):
        assert keyword in official_labels[str(i)].lower(), (
            f"Unexpected class {i}: {official_labels[str(i)]}"
        )

    # 3) Balanced sampling
    rng = np.random.default_rng(SEED)
    for split in ["train", "val", "test"]:
        labels = npz[f"{split}_labels"].ravel()
        assert len(labels) == OFFICIAL_SIZES[split], (split, len(labels))
        rows = []
        for class_id, class_name in enumerate(CLASSES):
            pool = np.flatnonzero(labels == class_id)
            chosen = np.sort(rng.choice(pool, size=N_PER_CLASS[split], replace=False))
            teacher_ref = set()
            if split == "test":
                teacher_ref = set(
                    rng.choice(chosen, size=N_TEACHER_REF_PER_CLASS, replace=False).tolist()
                )
            for idx in chosen:
                row = {"split": split, "idx": int(idx), "label": class_name}
                if split == "test":
                    row["teacher_ref"] = int(idx in teacher_ref)
                rows.append(row)
        df = pd.DataFrame(rows)
        df.to_csv(OUT_DIR / f"{split}.csv", index=False)
        print(f"{split}: {len(df)} images -> {OUT_DIR / (split + '.csv')}")
        print(df["label"].value_counts().sort_index().to_dict())

    test_df = pd.read_csv(OUT_DIR / "test.csv")
    print("test teacher_ref:", int(test_df["teacher_ref"].sum()), "images")
    assert len(pd.read_csv(OUT_DIR / "train.csv")) == 1200
    assert len(pd.read_csv(OUT_DIR / "val.csv")) == 80
    assert len(test_df) == 400 and test_df["teacher_ref"].sum() == 160
    print("make_splits OK")


if __name__ == "__main__":
    main()