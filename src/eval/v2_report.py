"""Compare v1 and v2 (raw and with abstention) from the score files of notebook 11.

Usage (from the repo root):
  python -m src.eval.v2_report --v1 hemareport_merged16
  python -m src.eval.v2_report --v1 hemareport_merged16 --v2 hemareport_v2_merged16

Reads results/scores/<run>_<lang>.jsonl. For each run and language the abstention
threshold is chosen from the external CALIBRATION part and the BloodMNIST
validation part only; the sealed external test part is read afterwards.
Writes results/v2_comparison.json and results/v2_table.md.
"""
import argparse
import json
from pathlib import Path

from src.eval.abstain import abstention_metrics, choose_threshold, confidence
from src.eval.compare_models import mcnemar_exact
from src.eval.stats import wilson_interval

ROOT = Path(__file__).resolve().parents[2]
SCORES_DIR = ROOT / "results" / "scores"
LANGS = ("en", "fr")


def load_scores(path: Path) -> list:
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _of_part(records: list, part: str) -> list:
    return [r for r in records if r["part"] == part]


def _correct_conf(records: list) -> tuple:
    correct = [r["pred"] == r["label"] for r in records]
    conf = [confidence(r["logprobs"])[1] for r in records]
    return correct, conf


def evaluate_run(records: list) -> dict:
    """One run, one language: threshold from calibration + val, then every other part."""
    calib_correct, calib_conf = _correct_conf(_of_part(records, "ext_calib"))
    _, val_conf = _correct_conf(_of_part(records, "val"))
    threshold = choose_threshold(list(zip(calib_correct, calib_conf)), val_conf)  # fixed before any test part

    test_correct = {r["key"]: r["pred"] == r["label"] for r in _of_part(records, "test")}
    parts = {}
    for part in sorted({r["part"] for r in records} - {"val", "ext_calib"}):
        rs = _of_part(records, part)
        correct, conf = _correct_conf(rs)
        n, k = len(rs), sum(correct)
        metrics = abstention_metrics(correct, conf, threshold)
        entry = {"n": n, "correct": k, "accuracy": k / n, "ci": wilson_interval(k, n), **{
            name: metrics[name] for name in ("n_answered", "coverage", "acc_answered", "wrong_caught_share")}}
        if part.startswith("shift_"):
            same = [test_correct[r["key"]] for r in rs if r["key"] in test_correct]
            entry["acc_unshifted"] = sum(same) / len(same) if same else None
        parts[part] = entry
    val_metrics = abstention_metrics(*_correct_conf(_of_part(records, "val")), threshold)
    return {"threshold": threshold, "val_coverage": val_metrics["coverage"], "parts": parts}


def compare_runs(a: list, b: list, part: str) -> dict:
    """Paired McNemar between two runs on the same images of one part."""
    ra = {r["key"]: r["pred"] == r["label"] for r in _of_part(a, part)}
    rb = {r["key"]: r["pred"] == r["label"] for r in _of_part(b, part)}
    if set(ra) != set(rb):
        raise ValueError(f"Part '{part}': the two runs do not cover the same keys "
                         f"({len(ra)} vs {len(rb)}, {len(set(ra) ^ set(rb))} differ)")
    only_a = sum(ra[k] and not rb[k] for k in ra)
    only_b = sum(rb[k] and not ra[k] for k in ra)
    n = len(ra)
    return {"n": n, "accuracy_a": sum(ra.values()) / n if n else None,
            "accuracy_b": sum(rb.values()) / n if n else None,
            "only_a_right": only_a, "only_b_right": only_b,
            "mcnemar_p": mcnemar_exact(only_a, only_b)}


def _acc(entry) -> str:
    if not entry:
        return "-"
    lo, hi = entry["ci"]
    return f"{entry['accuracy']:.3f} ({lo:.2f}-{hi:.2f})"


def _pair(values, fmt="{:.2f}") -> str:
    return " / ".join("-" if v is None else fmt.format(v) for v in values)


def build_markdown(results: dict, comparison: dict = None) -> str:
    """results = {'v1': {'en': evaluate_run(...), 'fr': ...}, 'v2': ...}."""
    lines = [
        "| Model | Ext. accuracy EN | Ext. accuracy FR | Ext. coverage EN / FR | "
        "Ext. accuracy when answering EN / FR | In-domain accuracy EN / FR | "
        "In-domain accuracy when answering EN / FR |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, by_lang in results.items():
        def part(lang, p):
            return by_lang[lang]["parts"].get(p)

        def get(lang, p, field):
            entry = part(lang, p)
            return entry[field] if entry else None

        lines.append(
            f"| {name} | {_acc(part('en', 'ext_test'))} | {_acc(part('fr', 'ext_test'))} | 1.00 / 1.00 | "
            f"{_pair([get(l, 'ext_test', 'accuracy') for l in LANGS], '{:.3f}')} | "
            f"{_pair([get(l, 'test', 'accuracy') for l in LANGS], '{:.3f}')} | "
            f"{_pair([get(l, 'test', 'accuracy') for l in LANGS], '{:.3f}')} |"
        )
        lines.append(
            f"| {name} + abstention | - | - | {_pair([get(l, 'ext_test', 'coverage') for l in LANGS])} | "
            f"{_pair([get(l, 'ext_test', 'acc_answered') for l in LANGS], '{:.3f}')} | "
            f"{_pair([get(l, 'test', 'accuracy') for l in LANGS], '{:.3f}')} | "
            f"{_pair([get(l, 'test', 'acc_answered') for l in LANGS], '{:.3f}')} |"
        )
    lines += ["", "Thresholds (chosen on calibration + validation only):", ""]
    for name, by_lang in results.items():
        info = ", ".join(f"{l.upper()} {by_lang[l]['threshold']:.3f} (val coverage {by_lang[l]['val_coverage']:.2f})"
                         for l in LANGS)
        lines.append(f"- {name}: {info}")

    shifts = sorted({p for by_lang in results.values() for l in LANGS for p in by_lang[l]["parts"]
                     if p.startswith("shift_")})
    if shifts:
        lines += ["", "Colour-shift diagnostic (same BloodMNIST images, accuracy original -> shifted):", "",
                  "| Model | " + " | ".join(s.replace("shift_", "") for s in shifts) + " |",
                  "|---|" + "---|" * len(shifts)]
        for name, by_lang in results.items():
            cells = []
            for s in shifts:
                pair = []
                for l in LANGS:
                    e = by_lang[l]["parts"].get(s)
                    pair.append("-" if not e or e.get("acc_unshifted") is None
                                else f"{e['acc_unshifted']:.2f}->{e['accuracy']:.2f}")
                cells.append(" / ".join(pair))
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
        lines.append("(EN / FR in each cell)")

    if comparison:
        lines += ["", "Paired comparison v1 vs v2 (exact McNemar):", ""]
        for part_name, by_lang in comparison.items():
            for lang, c in by_lang.items():
                lines.append(f"- {part_name} {lang.upper()}: n={c['n']}, v1 only right {c['only_a_right']}, "
                             f"v2 only right {c['only_b_right']}, p = {c['mcnemar_p']:.4g}")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--v1", required=True, help="run name of v1, for example hemareport_merged16")
    parser.add_argument("--v2", default=None, help="run name of v2")
    parser.add_argument("--scores-dir", type=Path, default=SCORES_DIR)
    parser.add_argument("--out-json", type=Path, default=ROOT / "results" / "v2_comparison.json")
    parser.add_argument("--out-md", type=Path, default=ROOT / "results" / "v2_table.md")
    args = parser.parse_args()

    runs = {"v1": args.v1}
    if args.v2:
        runs["v2"] = args.v2
    records = {label: {lang: load_scores(args.scores_dir / f"{name}_{lang}.jsonl") for lang in LANGS}
               for label, name in runs.items()}
    results = {label: {lang: evaluate_run(records[label][lang]) for lang in LANGS} for label in runs}
    comparison = None
    if args.v2:
        comparison = {part: {lang: compare_runs(records["v1"][lang], records["v2"][lang], part) for lang in LANGS}
                      for part in ("ext_test", "test")}

    args.out_json.write_text(json.dumps({"runs": runs, "results": results, "comparison": comparison},
                                        indent=2, ensure_ascii=False), encoding="utf-8")
    markdown = build_markdown(results, comparison)
    args.out_md.write_text(markdown, encoding="utf-8")
    print(markdown)
    print("written:", args.out_json, args.out_md)


if __name__ == "__main__":
    main()
