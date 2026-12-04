"""BERTScore of model reports against the teacher reports (the 160 reference test images).

Usage (from the repo root):
  python -m src.eval.bertscore

Needs: pip install bert-score. On first run it downloads roberta-large (EN) and a
multilingual BERT (FR). The LABEL line is removed from both sides: the label is scored
by accuracy, BERTScore only looks at the report text.
"""
import json
from pathlib import Path

from bert_score import score

from src.data.build_sft_dataset import format_answer
from src.data.quality_check import CLEAN_PATH, load_records

ROOT = Path(__file__).resolve().parents[2]
PRED_DIR = ROOT / "results" / "preds"
OUT_PATH = ROOT / "results" / "bertscore.json"
MODELS = {"HemaReport": "hemareport", "Qwen3.5-2B zero-shot": "zeroshot_qwen35_2b"}
LANGS = ("en", "fr")


def body(text: str) -> str:
    """Report text without the LABEL line."""
    lines = [line for line in text.strip().splitlines() if not line.strip().upper().startswith("LABEL")]
    return "\n".join(lines).strip()


def load_refs() -> dict:
    refs = {lang: {} for lang in LANGS}
    for record in load_records(CLEAN_PATH):
        if record["split"] != "test":
            continue
        for lang in LANGS:
            refs[lang][int(record["idx"])] = body(format_answer(lang, record["label"], record[lang]))
    return refs


def load_preds(name: str, lang: str) -> dict:
    preds = {}
    with (PRED_DIR / f"{name}_{lang}.jsonl").open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                record = json.loads(line)
                preds[int(record["idx"])] = body(record["output"])
    return preds


def main() -> None:
    refs = load_refs()
    results = {}
    for model_name, file_name in MODELS.items():
        results[model_name] = {}
        for lang in LANGS:
            preds = load_preds(file_name, lang)
            ids = sorted(set(preds) & set(refs[lang]))
            candidates = [preds[i] for i in ids]
            references = [refs[lang][i] for i in ids]
            _, _, f1 = score(candidates, references, lang=lang, verbose=False)
            results[model_name][lang] = {"n": len(ids), "bertscore_f1": round(float(f1.mean()), 4)}
            print(f"{model_name} | {lang} | n={len(ids)} | BERTScore F1 = {float(f1.mean()):.4f}")
    OUT_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("saved", OUT_PATH)


if __name__ == "__main__":
    main()
