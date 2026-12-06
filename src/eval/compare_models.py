"""Paired comparison of two prediction runs on the same test images.

Usage (from the repo root):
  python -m src.eval.compare_models --a hemareport --b hemareport_novision

For each language: counts of images where both are right, only A, only B, neither,
an exact McNemar p-value on the discordant pairs, and per-class accuracy.
"""
import argparse
import json
from collections import defaultdict
from math import comb
from pathlib import Path

from src.common import CLASSES, parse_label

ROOT = Path(__file__).resolve().parents[2]
PRED_DIR = ROOT / "results" / "preds"
OUT_PATH = ROOT / "results" / "ablation_comparison.json"


def load(name: str, lang: str) -> dict:
    records = {}
    with (PRED_DIR / f"{name}_{lang}.jsonl").open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                record = json.loads(line)
                records[int(record["idx"])] = record
    return records


def mcnemar_exact(only_a: int, only_b: int) -> float:
    """Two-sided exact binomial p-value on the discordant pairs."""
    n = only_a + only_b
    if n == 0:
        return 1.0
    k = min(only_a, only_b)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2**n)


def compare(a: dict, b: dict) -> dict:
    ids = sorted(set(a) & set(b))
    both = only_a = only_b = neither = 0
    per_class = defaultdict(lambda: [0, 0, 0])  # images, correct A, correct B
    for i in ids:
        label = a[i]["label"]
        ok_a = parse_label(a[i]["output"]) == label
        ok_b = parse_label(b[i]["output"]) == label
        both += ok_a and ok_b
        only_a += ok_a and not ok_b
        only_b += ok_b and not ok_a
        neither += not ok_a and not ok_b
        per_class[label][0] += 1
        per_class[label][1] += ok_a
        per_class[label][2] += ok_b
    n = len(ids)
    return {
        "n": n,
        "accuracy_a": round((both + only_a) / n, 4),
        "accuracy_b": round((both + only_b) / n, 4),
        "both_right": both,
        "only_a_right": only_a,
        "only_b_right": only_b,
        "both_wrong": neither,
        "mcnemar_p": round(mcnemar_exact(only_a, only_b), 6),
        "per_class_correct_a_b": {c: per_class[c][1:] for c in CLASSES},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--a", default="hemareport")
    parser.add_argument("--b", default="hemareport_novision")
    args = parser.parse_args()

    results = {}
    for lang in ("en", "fr"):
        results[lang] = compare(load(args.a, lang), load(args.b, lang))
        r = results[lang]
        print(f"[{lang}] n={r['n']} | A {r['accuracy_a']:.3f} | B {r['accuracy_b']:.3f} | "
              f"both right {r['both_right']} | only A {r['only_a_right']} | only B {r['only_b_right']} | "
              f"both wrong {r['both_wrong']} | McNemar p = {r['mcnemar_p']}")
        for label in CLASSES:
            correct_a, correct_b = r["per_class_correct_a_b"][label]
            print(f"      {label:22s} A {correct_a}/50  B {correct_b}/50")
    OUT_PATH.write_text(json.dumps({"a": args.a, "b": args.b, **results}, indent=2), encoding="utf-8")
    print("saved", OUT_PATH)


if __name__ == "__main__":
    main()
