"""Morphological fidelity of generated reports.

Usage (from the repo root):
  python -m src.eval.morph_fidelity

For each class and language, signature phrases (2-3 word sequences) are mined from the
TRAIN teacher reports: frequent in the class, rare in the other classes. A generated
report is then scored by how many signature phrases of a class it contains.

Caveat: signatures come from the teacher (who saw the true label). The metric measures
conformity to the teacher's description of each class, not medical ground truth.
"""
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from src.common import CLASSES
from src.data.build_sft_dataset import format_answer
from src.data.quality_check import CLEAN_PATH, load_records

ROOT = Path(__file__).resolve().parents[2]
PRED_DIR = ROOT / "results" / "preds"
OUT_PATH = ROOT / "results" / "morph_fidelity.json"
SIG_PATH = ROOT / "results" / "signatures.json"
MODELS = {"HemaReport": "hemareport", "Qwen3.5-2B zero-shot": "zeroshot_qwen35_2b"}
LANGS = ("en", "fr")
N_SIGNATURES = 8
MIN_CLASS_DF = 0.20
DROP_LINE = re.compile(r"(label|conclusion)\s*:", re.IGNORECASE)
HEADER = re.compile(r"(findings|observations)\s*:", re.IGNORECASE)


def findings_text(text: str) -> str:
    """Findings only: no LABEL or CONCLUSION line; the FINDINGS header is stripped, its text kept."""
    kept = []
    for line in text.strip().splitlines():
        stripped = line.strip().lstrip("-*").strip()
        if not stripped or DROP_LINE.match(stripped):
            continue
        header = HEADER.match(stripped)
        if header:
            stripped = stripped[header.end():].strip()
        if stripped:
            kept.append(stripped)
    return " ".join(kept).lower()


def phrases(text: str) -> set:
    words = re.findall(r"\w+", text.lower())
    found = set()
    for n in (2, 3):
        for i in range(len(words) - n + 1):
            found.add(" ".join(words[i : i + n]))
    return found


def build_signatures(lang: str) -> dict:
    docs = defaultdict(list)
    for record in load_records(CLEAN_PATH):
        if record["split"] != "train":
            continue
        answer = format_answer(lang, record["label"], record[lang])
        docs[record["label"]].append(phrases(findings_text(answer)))

    share = {}
    for label, sets in docs.items():
        counts = Counter()
        for phrase_set in sets:
            counts.update(phrase_set)
        share[label] = {p: c / len(sets) for p, c in counts.items()}

    signatures = {}
    for label in CLASSES:
        scored = []
        for phrase, value in share[label].items():
            if value < MIN_CLASS_DF:
                continue
            other = max(share[o].get(phrase, 0.0) for o in CLASSES if o != label)
            scored.append((value - other, phrase))
        scored.sort(reverse=True)
        kept = []
        for _, phrase in scored:
            if any(phrase in k or k in phrase for k in kept):
                continue
            kept.append(phrase)
            if len(kept) == N_SIGNATURES:
                break
        signatures[label] = kept
    return signatures


def coverage(phrase_set: set, signature: list) -> float:
    if not signature:
        return 0.0
    return sum(1 for s in signature if s in phrase_set) / len(signature)


def mean(values: list) -> float:
    return round(sum(values) / len(values), 4) if values else 0.0


def score_file(path: Path, signatures: dict) -> dict:
    true_all, true_ok, true_bad, pred_bad = [], [], [], []
    report_correct = report_matches_label = total = 0
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            record = json.loads(line)
            phrase_set = phrases(findings_text(record["output"]))
            scores = {c: coverage(phrase_set, signatures[c]) for c in CLASSES}
            true_cov = scores[record["label"]]
            best = max(scores.values())
            winners = [c for c, v in scores.items() if v == best]
            report_class = winners[0] if best > 0 and len(winners) == 1 else "none"

            total += 1
            true_all.append(true_cov)
            report_correct += report_class == record["label"]
            report_matches_label += report_class == record["pred"]
            if record["pred"] == record["label"]:
                true_ok.append(true_cov)
            else:
                true_bad.append(true_cov)
                pred_bad.append(scores.get(record["pred"], 0.0))
    return {
        "n": total,
        "true_class_coverage": mean(true_all),
        "coverage_when_correct": mean(true_ok),
        "coverage_when_wrong": mean(true_bad),
        "predicted_class_coverage_when_wrong": mean(pred_bad),
        "report_only_accuracy": round(report_correct / total, 4),
        "report_matches_label_line": round(report_matches_label / total, 4),
    }


def main() -> None:
    all_signatures = {lang: build_signatures(lang) for lang in LANGS}
    SIG_PATH.write_text(json.dumps(all_signatures, indent=2, ensure_ascii=False), encoding="utf-8")
    for lang in LANGS:
        print(f"--- signatures ({lang}) ---")
        for label in CLASSES:
            print(f"{label}: {all_signatures[lang][label]}")

    results = {}
    for model_name, file_name in MODELS.items():
        results[model_name] = {}
        for lang in LANGS:
            path = PRED_DIR / f"{file_name}_{lang}.jsonl"
            if not path.exists():
                print("missing", path)
                continue
            results[model_name][lang] = score_file(path, all_signatures[lang])
            print(model_name, lang, results[model_name][lang])
    OUT_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("saved", OUT_PATH, "and", SIG_PATH)


if __name__ == "__main__":
    main()
