"""Export the selected BloodMNIST images to PNG files and load them back.

Usage (from the repo root):  python -m src.data.images
Reads data/splits/*.csv and data/raw/bloodmnist_224.npz, writes
data/images/{split}/{idx:05d}.png (1,680 files). The PNG folder is small enough
to upload to Colab and is NOT committed to git.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
SPLITS_DIR = ROOT / "data" / "splits"
IMAGES_DIR = ROOT / "data" / "images"


def image_path(split: str, idx: int) -> Path:
    """Path of the PNG for an official (split, idx) pair."""
    return IMAGES_DIR / split / f"{int(idx):05d}.png"


def load_image(split: str, idx: int) -> Image.Image:
    """Load one exported image as an RGB PIL image."""
    return Image.open(image_path(split, idx)).convert("RGB")


def export_images() -> None:
    npz = np.load(next(RAW_DIR.glob("bloodmnist*224*.npz")))
    for split in ["train", "val", "test"]:
        indices = pd.read_csv(SPLITS_DIR / f"{split}.csv")["idx"].tolist()
        images = npz[f"{split}_images"]  # loads the whole split in RAM (up to ~1.8 GB)
        (IMAGES_DIR / split).mkdir(parents=True, exist_ok=True)
        for idx in indices:
            Image.fromarray(images[idx]).save(image_path(split, idx))
        print(f"{split}: {len(indices)} PNG files -> {IMAGES_DIR / split}")
        del images


if __name__ == "__main__":
    export_images()
    print("export OK")