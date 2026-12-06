"""Pick demo examples from the merged model predictions and save images + stored outputs."""
import json
import os
import random
from collections import defaultdict
from pathlib import Path

from datasets import load_dataset

HF_USER = "rayensn"
PRED = "results/preds/hemareport_merged16_{lang}.jsonl"
OUT_DIR = Path("app/examples")
PER_CLASS = 2
N_ERRORS = 2
SEED = 42


def load_preds(lang):
    with open(PRED.format(lang=lang), encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return {int(r["idx"]): r for r in rows}


def main():
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    token = os.environ.get("HF_TOKEN")

    en, fr = load_preds("en"), load_preds("fr")
    rng = random.Random(SEED)

    good = defaultdict(list)
    bad = []
    for idx in sorted(en):
        ok_en = en[idx]["pred"] == en[idx]["label"]
        ok_fr = fr[idx]["pred"] == fr[idx]["label"]
        if ok_en and ok_fr:
            good[en[idx]["label"]].append(idx)
        elif not (ok_en and ok_fr):
            bad.append(idx)

    chosen = []
    for label in sorted(good):
        ids = good[label][:]
        rng.shuffle(ids)
        chosen += [(i, True) for i in ids[:PER_CLASS]]
    rng.shuffle(bad)
    chosen += [(i, False) for i in bad[:N_ERRORS]]

    test = load_dataset(f"{HF_USER}/hemareport-test", token=token)["test"]
    row_of = {int(i): n for n, i in enumerate(test["idx"])}

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    examples = []
    for idx, correct in chosen:
        label = en[idx]["label"]
        name = f"{'ok' if correct else 'error'}_{label}_{idx}.png"
        test[row_of[idx]]["image"].convert("RGB").save(OUT_DIR / name)
        examples.append({
            "file": name, "idx": idx, "label": label, "correct": correct,
            "pred_en": en[idx]["pred"], "pred_fr": fr[idx]["pred"],
            "output_en": en[idx]["output"], "output_fr": fr[idx]["output"],
        })

    (OUT_DIR / "examples.json").write_text(
        json.dumps(examples, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"saved {len(examples)} examples to {OUT_DIR}")
    print("correct:", sum(e["correct"] for e in examples), "| errors:", sum(not e["correct"] for e in examples))


if __name__ == "__main__":
    main()
