"""Error analysis of HemaReport predictions (EN and FR).

Usage (from the repo root):
  python -m src.eval.error_analysis

Writes results/error_analysis.md and results/figures/error_cases.png.
Test images are read from the private dataset <user>/hemareport-test on the Hub.
"""
import json
import math
import os
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from datasets import load_dataset
from dotenv import load_dotenv
from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[2]
PRED_DIR = ROOT / "results" / "preds"
MD_PATH = ROOT / "results" / "error_analysis.md"
FIG_PATH = ROOT / "results" / "figures" / "error_cases.png"
NAME = "hemareport"


def load(lang: str) -> dict:
    records = {}
    with (PRED_DIR / f"{NAME}_{lang}.jsonl").open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                record = json.loads(line)
                records[int(record["idx"])] = record
    return records


def load_images(token: str, user: str, wanted: list) -> dict:
    data = load_dataset(f"{user}/hemareport-test", token=token)
    if hasattr(data, "keys"):
        data = data[list(data.keys())[0]]
    row_of = {int(idx): row for row, idx in enumerate(data["idx"])}
    return {idx: data[row_of[idx]]["image"] for idx in wanted if idx in row_of}


def main() -> None:
    load_dotenv(ROOT / ".env")
    token = os.environ["HF_TOKEN"]
    user = HfApi(token=token).whoami()["name"]

    en, fr = load("en"), load("fr")
    ids = sorted(set(en) & set(fr))
    wrong_en = {i for i in ids if en[i]["pred"] != en[i]["label"]}
    wrong_fr = {i for i in ids if fr[i]["pred"] != fr[i]["label"]}
    both = wrong_en & wrong_fr
    same_class = {i for i in both if en[i]["pred"] == fr[i]["pred"]}
    disagree = {i for i in ids if en[i]["pred"] != fr[i]["pred"]}

    summary = [
        f"- images: {len(ids)}",
        f"- wrong in EN: {len(wrong_en)}, wrong in FR: {len(wrong_fr)}",
        f"- wrong in both languages: {len(both)} (same wrong class in both: {len(same_class)})",
        f"- wrong only in EN: {len(wrong_en - wrong_fr)}, only in FR: {len(wrong_fr - wrong_en)}",
        f"- EN and FR predict different classes: {len(disagree)}",
    ]
    by_true = Counter(en[i]["label"] for i in wrong_en | wrong_fr)

    lines = ["# Error analysis - HemaReport", "", *summary, "", "## Wrong images per true class (EN or FR)", ""]
    lines += [f"- {label}: {n}" for label, n in by_true.most_common()]
    lines += ["", "## All errors", "", "| idx | true | EN pred | FR pred | wrong in |", "|---|---|---|---|---|"]
    errors = sorted(wrong_en | wrong_fr)
    for i in errors:
        where = "EN+FR" if i in both else ("EN" if i in wrong_en else "FR")
        lines.append(f"| {i} | {en[i]['label']} | {en[i]['pred']} | {fr[i]['pred']} | {where} |")
    MD_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(summary))
    print("saved", MD_PATH)

    images = load_images(token, user, errors)
    cols = 6
    rows = math.ceil(len(errors) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(13, rows * 2.5))
    for ax in axes.flat:
        ax.axis("off")
    for ax, i in zip(axes.flat, errors):
        if i in images:
            ax.imshow(images[i])
        ax.set_title(f"#{i} true: {en[i]['label']}\nEN: {en[i]['pred']}\nFR: {fr[i]['pred']}", fontsize=6.5)
    fig.tight_layout()
    FIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_PATH, dpi=130)
    print("saved", FIG_PATH)


if __name__ == "__main__":
    main()
