"""Quality-check the teacher reports and write a cleaned file plus a markdown summary.

Usage (from the repo root):
  python -m src.data.quality_check            # check everything, write the outputs
  python -m src.data.quality_check --show 3   # also print 3 random clean reports per language

Outputs:
  data/reports/teacher_reports_clean.jsonl     records that pass every hard check
  data/reports/teacher_reports_rejected.jsonl  dropped records, with the reasons
  results/data_qc.md                           summary (no report text, safe to commit)
"""
import argparse
import json
import random
import re
import statistics
from collections import Counter
from pathlib import Path

import pandas as pd

from src.common import CLASSES, classes_in_text

ROOT = Path(__file__).resolve().parents[2]
REPORTS_PATH = ROOT / "data" / "reports" / "teacher_reports.jsonl"
CLEAN_PATH = ROOT / "data" / "reports" / "teacher_reports_clean.jsonl"
REJECTED_PATH = ROOT / "data" / "reports" / "teacher_reports_rejected.jsonl"
QC_PATH = ROOT / "results" / "data_qc.md"
SPLITS_DIR = ROOT / "data" / "splits"

LANGS = ("en", "fr")
LONG_FINDING_WORDS = 25  # soft limit (the teacher prompt asks for 20 words at most)
FORBIDDEN_WORDS = [
    "label", "étiquette", "etiquette", "instruction",
    "diagnos", "patient", "treatment", "traitement", "therap", "thérap",
    "recommend", "recommand", "consult",
]
FORBIDDEN_RE = re.compile(r"\b(" + "|".join(FORBIDDEN_WORDS) + ")", re.IGNORECASE)


def load_split_tables():
    """Return {(split, idx): label} for every known image and the set of ids that need a report."""
    labels, expected = {}, set()
    for split in ("train", "val", "test"):
        table = pd.read_csv(SPLITS_DIR / f"{split}.csv")
        for row in table.itertuples():
            labels[(split, int(row.idx))] = row.label
        if split == "test":
            table = table[table["teacher_ref"].astype(bool)]  # only the 160 reference images
        expected.update((split, int(i)) for i in table["idx"])
    return labels, expected


def load_records(path: Path) -> list:
    records = []
    with path.open(encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                print(f"WARNING: line {line_number} is not valid JSON, skipped")
    return records


def deduplicate(records: list):
    """Keep the first record of each (split, idx)."""
    seen, unique = set(), []
    for record in records:
        key = (record["split"], int(record["idx"]))
        if key not in seen:
            seen.add(key)
            unique.append(record)
    return unique, len(records) - len(unique)


def hard_issues(record: dict, true_label: str) -> list:
    """Problems that make a report unusable for training."""
    issues = []
    if record.get("label") != true_label:
        issues.append("label_differs_from_csv")
    for lang in LANGS:
        report = record.get(lang) or {}
        findings = [str(x).strip() for x in (report.get("findings") or [])]
        conclusion = (report.get("conclusion") or "").strip()
        if not 2 <= len(findings) <= 5 or any(not x for x in findings):
            issues.append(f"{lang}_bad_findings")
        if not conclusion:
            issues.append(f"{lang}_empty_conclusion")
        elif classes_in_text(conclusion) != {true_label}:
            issues.append(f"{lang}_conclusion_names_wrong_class")
        if FORBIDDEN_RE.search(" ".join(findings) + " " + conclusion):
            issues.append(f"{lang}_forbidden_word")
    return issues


def soft_flags(record: dict) -> list:
    """Things worth counting but not worth dropping a report for."""
    flags = []
    for lang in LANGS:
        findings = [str(x) for x in record[lang]["findings"]]
        if any(len(x.split()) > LONG_FINDING_WORDS for x in findings):
            flags.append(f"{lang}_long_finding")
        if classes_in_text(" ".join(findings)) - {record["label"]}:
            flags.append(f"{lang}_other_class_named_in_findings")
    if abs(len(record["en"]["findings"]) - len(record["fr"]["findings"])) > 1:
        flags.append("en_fr_findings_count_gap")
    return flags


def report_words(record: dict, lang: str) -> int:
    report = record[lang]
    return len((" ".join(map(str, report["findings"])) + " " + report["conclusion"]).split())


def opening(record: dict, lang: str) -> str:
    return " ".join(str(record[lang]["findings"][0]).lower().split()[:3])


def write_jsonl(path: Path, records: list) -> None:
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def build_summary(total_lines, duplicates, clean, rejected, reasons, soft, missing) -> str:
    lines = ["# Teacher report quality check", ""]
    lines += [f"- Lines read: {total_lines}", f"- Duplicates removed (first kept): {duplicates}",
              f"- Kept: {len(clean)}", f"- Rejected: {len(rejected)}",
              f"- Expected ids still without a clean report: {len(missing)}", ""]

    lines += ["## Kept reports per split and class", "", "| split | " + " | ".join(CLASSES) + " | total |",
              "|---|" + "---|" * (len(CLASSES) + 1)]
    counts = Counter((r["split"], r["label"]) for r in clean)
    for split in ("train", "val", "test"):
        row = [counts[(split, name)] for name in CLASSES]
        lines.append(f"| {split} | " + " | ".join(map(str, row)) + f" | {sum(row)} |")
    lines.append("")

    lines += ["## Hard rejections (reason: count)", ""]
    lines += [f"- {reason}: {count}" for reason, count in reasons.most_common()] or ["- none"]
    lines += ["", "## Soft flags on kept reports (flag: count)", ""]
    lines += [f"- {flag}: {count}" for flag, count in soft.most_common()] or ["- none"]

    lines += ["", "## Length (words per report: findings + conclusion)", "",
              "| language | mean | min | max |", "|---|---|---|---|"]
    for lang in LANGS:
        words = [report_words(r, lang) for r in clean] or [0]
        lines.append(f"| {lang} | {statistics.mean(words):.1f} | {min(words)} | {max(words)} |")

    lines += ["", "## Most frequent openings of the first finding (diversity check)", ""]
    for lang in LANGS:
        top = Counter(opening(r, lang) for r in clean).most_common(5)
        share = " ; ".join(f"'{text}' {count / max(len(clean), 1):.0%}" for text, count in top)
        lines.append(f"- {lang}: {share}")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--show", type=int, default=0, help="print N random clean reports per language")
    args = parser.parse_args()

    labels, expected = load_split_tables()
    records = load_records(REPORTS_PATH)
    unique, duplicates = deduplicate(records)

    clean, rejected = [], []
    reasons, soft = Counter(), Counter()
    for record in unique:
        key = (record["split"], int(record["idx"]))
        issues = ["unknown_id"] if key not in labels else hard_issues(record, labels[key])
        if issues:
            rejected.append({**record, "qc_issues": issues})
            reasons.update(issues)
        else:
            clean.append(record)
            soft.update(soft_flags(record))

    write_jsonl(CLEAN_PATH, clean)
    write_jsonl(REJECTED_PATH, rejected)
    kept_ids = {(r["split"], int(r["idx"])) for r in clean}
    missing = sorted(expected - kept_ids)

    QC_PATH.parent.mkdir(parents=True, exist_ok=True)
    summary = build_summary(len(records), duplicates, clean, rejected, reasons, soft, missing)
    QC_PATH.write_text(summary, encoding="utf-8")
    print(summary)

    if args.show:
        rng = random.Random(0)
        for lang in LANGS:
            print(f"===== {args.show} random clean reports ({lang}) =====")
            for record in rng.sample(clean, min(args.show, len(clean))):
                print(f"[{record['split']}/{record['idx']}] true label: {record['label']}")
                for finding in record[lang]["findings"]:
                    print("  -", finding)
                print("  =>", record[lang]["conclusion"], "\n")


if __name__ == "__main__":
    main()