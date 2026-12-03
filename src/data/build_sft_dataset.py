"""Build the SFT dataset (one row per image and language) and optionally push it to the Hub.

Usage (from the repo root, after src.data.quality_check):
  python -m src.data.build_sft_dataset            # write data/sft/*.jsonl only
  python -m src.data.build_sft_dataset --push     # also push a PRIVATE dataset to the Hub

Splits: train (training), validation (monitoring), test_ref (teacher reports used only
as references for the report-quality metric, never for training).
"""
import argparse
import json
import os
from pathlib import Path

from src.common import PROMPTS
from src.data.images import image_path
from src.data.quality_check import CLEAN_PATH, LANGS, load_records

ROOT = Path(__file__).resolve().parents[2]
SFT_DIR = ROOT / "data" / "sft"
SPLIT_NAMES = {"train": "train", "val": "validation", "test": "test_ref"}
SECTION_HEADERS = {"en": "FINDINGS:", "fr": "OBSERVATIONS :"}


def format_answer(lang: str, label: str, report: dict) -> str:
    """Target text: LABEL line, bullet findings, then the conclusion."""
    bullets = "\n".join(f"- {str(item).strip()}" for item in report["findings"])
    return f"LABEL: {label}\n\n{SECTION_HEADERS[lang]}\n{bullets}\n\nCONCLUSION: {report['conclusion'].strip()}"


def build_rows(records: list) -> dict:
    rows = {name: [] for name in SPLIT_NAMES.values()}
    for record in records:
        path = image_path(record["split"], int(record["idx"]))
        if not Path(path).exists():
            raise FileNotFoundError(f"Missing image: {path} (run python -m src.data.images)")
        for lang in LANGS:
            rows[SPLIT_NAMES[record["split"]]].append({
                "image": str(path),
                "idx": int(record["idx"]),
                "label": record["label"],
                "lang": lang,
                "prompt": PROMPTS[lang],
                "answer": format_answer(lang, record["label"], record[lang]),
                "teacher_model": record.get("model", ""),
            })
    for split_rows in rows.values():
        split_rows.sort(key=lambda r: (r["idx"], r["lang"]))
    return rows


def write_local(rows: dict) -> None:
    SFT_DIR.mkdir(parents=True, exist_ok=True)
    for name, split_rows in rows.items():
        with (SFT_DIR / f"{name}.jsonl").open("w", encoding="utf-8") as f:
            for row in split_rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")


def push_to_hub(rows: dict, repo_name: str) -> None:
    from datasets import Dataset, DatasetDict, Image, load_dataset
    from dotenv import load_dotenv
    from huggingface_hub import HfApi

    load_dotenv(ROOT / ".env")
    token = os.environ["HF_TOKEN"]
    user = HfApi(token=token).whoami()["name"]
    repo_id = f"{user}/{repo_name}"

    splits = {name: Dataset.from_list(split_rows).cast_column("image", Image())
              for name, split_rows in rows.items() if split_rows}
    DatasetDict(splits).push_to_hub(repo_id, private=True, token=token)
    print("pushed (private):", repo_id)

    # read it back to make sure the upload is usable
    check = load_dataset(repo_id, token=token)
    for name, split in check.items():
        print(f"  {name}: {len(split)} rows")
    print("sample answer:\n" + check["train"][0]["answer"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--push", action="store_true", help="push a private dataset to the Hub")
    parser.add_argument("--repo-name", default="hemareport-reports")
    args = parser.parse_args()

    rows = build_rows(load_records(CLEAN_PATH))
    write_local(rows)
    for name, split_rows in rows.items():
        print(f"{name}: {len(split_rows)} rows -> {SFT_DIR / (name + '.jsonl')}")
    if args.push:
        push_to_hub(rows, args.repo_name)


if __name__ == "__main__":
    main()