"""Train a ResNet-18 baseline on BloodMNIST (224x224) and predict the 400 test images.

Usage (from the repo root, on a GPU machine such as Colab):
  python -m src.baselines.train_resnet --mode full --epochs 8 --name resnet18_full --out-dir results/preds
  python -m src.baselines.train_resnet --mode subset --epochs 20 --name resnet18_subset --out-dir results/preds

mode=full   : all official training images (11,959)
mode=subset : the same 1,200 images the VLM is fine-tuned on (data/splits/train.csv)
Both are evaluated on the 400 images of data/splits/test.csv. Predictions are written to
<out-dir>/<name>_en.jsonl in the same format as the VLM predictions, so that
src.eval.metrics can score them. The "_en" suffix is only a naming convention
(a ResNet has no language).
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models

from src.common import CLASSES

ROOT = Path(__file__).resolve().parents[2]
SPLITS_DIR = ROOT / "data" / "splits"
RAW_DIR = ROOT / "data" / "raw"
SEED = 42
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class ArrayDataset(Dataset):
    """Images kept as a uint8 numpy array (N, H, W, 3); light flip augmentation when training."""

    def __init__(self, images: np.ndarray, labels: np.ndarray, train: bool):
        self.images = images
        self.labels = labels
        self.train = train

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, i: int):
        x = torch.from_numpy(self.images[i]).permute(2, 0, 1)  # uint8, (3, H, W)
        if self.train:
            if torch.rand(1).item() < 0.5:
                x = x.flip(2)  # horizontal flip
            if torch.rand(1).item() < 0.5:
                x = x.flip(1)  # vertical flip
        return x, int(self.labels[i])


def load_medmnist():
    from medmnist import BloodMNIST

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    train_ds = BloodMNIST(split="train", download=True, size=224, root=str(RAW_DIR))
    test_ds = BloodMNIST(split="test", download=True, size=224, root=str(RAW_DIR))
    return train_ds, test_ds


def check_labels(labels: np.ndarray, names: list) -> None:
    for numeric, name in zip(labels, names):
        assert CLASSES[int(numeric)] == name, f"label mismatch: {CLASSES[int(numeric)]} vs {name}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=["full", "subset"], required=True)
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results" / "preds")
    args = parser.parse_args()

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = "cuda"

    train_ds, test_ds = load_medmnist()
    train_images, train_labels = train_ds.imgs, train_ds.labels.reshape(-1)
    if args.mode == "subset":
        table = pd.read_csv(SPLITS_DIR / "train.csv")
        indices = table["idx"].to_numpy()
        check_labels(train_labels[indices], table["label"].tolist())
        train_images, train_labels = train_images[indices], train_labels[indices]

    test_table = pd.read_csv(SPLITS_DIR / "test.csv")
    test_indices = test_table["idx"].to_numpy()
    test_images = test_ds.imgs[test_indices]
    check_labels(test_ds.labels.reshape(-1)[test_indices], test_table["label"].tolist())
    print(f"mode={args.mode} train={len(train_images)} test={len(test_images)} epochs={args.epochs}")

    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
    model.to(device)

    loader = DataLoader(ArrayDataset(train_images, train_labels, train=True),
                        batch_size=BATCH_SIZE, shuffle=True, num_workers=2, drop_last=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs * len(loader))
    scaler = torch.amp.GradScaler("cuda")
    criterion = nn.CrossEntropyLoss()
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)

    def prepare(x: torch.Tensor) -> torch.Tensor:
        return (x.to(device).float().div(255.0) - mean) / std

    started = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss, steps = 0.0, 0
        for x, y in loader:
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                loss = criterion(model(prepare(x)), y.to(device))
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total_loss += loss.item()
            steps += 1
        print(f"epoch {epoch}/{args.epochs} loss={total_loss / steps:.4f} ({time.time() - started:.0f}s)")

    # Predict the 400 test images (fixed number of epochs, no selection on the test set).
    model.eval()
    predictions = []
    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.float16):
        for start in range(0, len(test_images), 100):
            batch = torch.from_numpy(test_images[start:start + 100]).permute(0, 3, 1, 2)
            predictions.extend(model(prepare(batch)).argmax(dim=1).cpu().tolist())

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / f"{args.name}_en.jsonl"
    correct = 0
    with out_path.open("w", encoding="utf-8") as f:
        for row, numeric in zip(test_table.itertuples(), predictions):
            predicted = CLASSES[numeric]
            correct += int(predicted == row.label)
            record = {
                "split": "test", "idx": int(row.idx), "label": row.label, "lang": "en",
                "model_id": "resnet18-imagenet-finetuned", "name": args.name,
                "output": f"LABEL: {predicted}", "pred": predicted, "seconds": 0.0,
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"test accuracy={correct / len(predictions):.3f} -> {out_path}")


if __name__ == "__main__":
    main()