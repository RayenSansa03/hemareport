"""Plot confusion matrices (EN and FR) from prediction files.

Usage (from the repo root):
  python -m src.eval.plot_confusion --name hemareport --title HemaReport --out results/figures/confusion_matrix.png
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.common import CLASSES

ROOT = Path(__file__).resolve().parents[2]


def load(path: Path) -> list:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_matrix(records: list):
    rows = list(CLASSES)
    columns = rows + ["unknown"]
    matrix = np.zeros((len(rows), len(columns)), dtype=int)
    for record in records:
        pred = record["pred"] if record["pred"] in columns else "unknown"
        matrix[rows.index(record["label"]), columns.index(pred)] += 1
    return matrix, rows, columns


def draw(ax, records: list, title: str) -> None:
    matrix, rows, columns = build_matrix(records)
    share = matrix / matrix.sum(axis=1, keepdims=True)
    ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(columns)))
    ax.set_xticklabels([c.replace("_", " ") for c in columns], rotation=45, ha="right")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r.replace("_", " ") for r in rows])
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            if matrix[i, j]:
                color = "white" if share[i, j] > 0.5 else "black"
                ax.text(j, i, str(matrix[i, j]), ha="center", va="center", color=color, fontsize=8)
    accuracy = np.trace(matrix[:, : len(rows)]) / matrix.sum()
    ax.set_title(f"{title} (accuracy {accuracy:.1%})")
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", default="hemareport", help="prediction file prefix in results/preds")
    parser.add_argument("--title", default="HemaReport")
    parser.add_argument("--out", default="results/figures/confusion_matrix.png")
    args = parser.parse_args()

    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5))
    for ax, lang in zip(axes, ("en", "fr")):
        records = load(ROOT / "results" / "preds" / f"{args.name}_{lang}.jsonl")
        draw(ax, records, f"{args.title} - {lang.upper()}")
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print("saved", out)


if __name__ == "__main__":
    main()
