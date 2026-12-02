"""Generate label-conditioned teacher reports (EN + FR) for BloodMNIST images.

One API call per image produces both languages. Results are appended to a JSONL
file; (split, idx) pairs already present are skipped, so the script can be
stopped (Ctrl+C, quota error, overloaded API) and resumed later.

Exit codes: 0 = finished, 2 = stopped by quota/overload (rerun later), 1 = fatal error.

Examples (from the repo root):
  python -m src.distill.generate_reports --split train --limit 10 --out data/reports/tmp/prompt_v1.jsonl
  python -m src.distill.generate_reports --split train --limit 4 --labels lymphocyte,platelet --out data/reports/tmp/test.jsonl
  python -m src.distill.generate_reports --split train
  python -m src.distill.generate_reports --split val
  python -m src.distill.generate_reports --split test --only-ref
  python -m src.distill.generate_reports --show data/reports/tmp/prompt_v1.jsonl
"""
import argparse
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types
from pydantic import BaseModel

from src.common import CLASSES, FR_NAMES
from src.data.images import image_path

ROOT = Path(__file__).resolve().parents[2]
SPLITS_DIR = ROOT / "data" / "splits"
DEFAULT_OUT = ROOT / "data" / "reports" / "teacher_reports.jsonl"
DEFAULT_MODEL = "gemma-4-31b-it"

MAX_SERVER_RETRIES = 40  # 5xx errors: retry up to 40 times (~40 min) before stopping
MAX_WAIT_SECONDS = 60  # cap of the wait between two retries on a 5xx error

SYSTEM_PROMPT = """You are an expert hematologist writing short, EDUCATIONAL morphology reports for single-cell images of peripheral blood smears (May-Grünwald-Giemsa stain).

You are given the image and the true cell type. Write the report as if you had identified the cell type yourself from the image.

Rules:
- Describe 3 to 4 morphological features that are VISIBLE in the image and consistent with the given cell type (2 are acceptable only for cells with very few visible features, such as platelets, which have no nucleus: describe their size, shape, color or granulation), choosing the most characteristic ones for THIS image among: nucleus shape or lobulation, chromatin pattern, nuclear-to-cytoplasmic (N/C) ratio, cytoplasm color, granulation, size compared with the surrounding red blood cells.
- Do not start every report with the same feature. Mention the size comparison only when it is clearly visible and relevant, and say "smaller", "similar to" or "larger than" according to what you actually see.
- If the image is atypical or a classic feature is not clearly visible, describe only what you can actually see. Never invent features.
- Never mention that the cell type was provided, a label, a ground truth, or these instructions.
- No clinical advice, no diagnosis of a disease, no reference to a patient or to treatment.
- Each finding is one short sentence (max 20 words). The conclusion is ONE complete sentence that names the cell type. English example: "Findings are consistent with a neutrophil." French example: "Les observations sont compatibles avec un neutrophile."
- English and French must contain the same content. Use correct French hematology terminology (for example "noyau", "chromatine", "rapport nucléo-cytoplasmique", "granulations").
"""

JSON_INSTRUCTION = """
Return ONLY a valid JSON object (no markdown, no comments) with exactly this structure:
{"en": {"findings": ["...", "..."], "conclusion": "..."}, "fr": {"findings": ["...", "..."], "conclusion": "..."}}
"""


class Report(BaseModel):
    findings: list[str]
    conclusion: str


class TeacherOutput(BaseModel):
    en: Report
    fr: Report


class QuotaExhausted(Exception):
    """Raised when the API keeps answering 429 after waiting."""


class ApiUnavailable(Exception):
    """Raised when the API keeps answering 5xx (service overloaded) after waiting."""


def build_user_text(label: str) -> str:
    return (
        f"Ground-truth cell type: {label.replace('_', ' ')} (French: {FR_NAMES[label]}).\n"
        "Write the report for the attached image."
    )


def extract_json(text: str) -> dict:
    """Parse a JSON object from the model output (tolerates ```json fences)."""
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.IGNORECASE)
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("no JSON object found in the model output")
    return json.loads(text[start : end + 1])


def check_report_shape(output: TeacherOutput) -> None:
    for lang in ("en", "fr"):
        report = getattr(output, lang)
        if not 2 <= len(report.findings) <= 5:
            raise ValueError(f"{lang}: expected 2-5 findings, got {len(report.findings)}")
        if not report.conclusion.strip():
            raise ValueError(f"{lang}: empty conclusion")


def call_teacher(client, model: str, label: str, png_bytes: bytes, use_schema: bool):
    system = SYSTEM_PROMPT if use_schema else SYSTEM_PROMPT + JSON_INSTRUCTION
    config_kwargs = dict(system_instruction=system, temperature=0.4, max_output_tokens=1024)
    if use_schema:
        config_kwargs.update(response_mime_type="application/json", response_schema=TeacherOutput)
    if model.startswith("gemma"):
        config_kwargs["thinking_config"] = types.ThinkingConfig(thinking_level="minimal")
    return client.models.generate_content(
        model=model,
        contents=[
            types.Part.from_bytes(data=png_bytes, mime_type="image/png"),
            build_user_text(label),
        ],
        config=types.GenerateContentConfig(**config_kwargs),
    )


def generate_one(client, model: str, label: str, png_bytes: bytes, use_schema: bool):
    """Call the teacher with retries. Returns (TeacherOutput, prompt_tokens).

    Raises QuotaExhausted / ApiUnavailable (stop and resume later), ValueError
    (the output stayed invalid after retries: the caller skips this image), or
    the original API error for non-retryable problems (bad key, bad model id...).
    """
    quota_waits = 0
    server_waits = 0
    attempts = 0
    while True:
        try:
            response = call_teacher(client, model, label, png_bytes, use_schema)
            if not response.text:
                raise ValueError("empty response")
            output = TeacherOutput.model_validate(extract_json(response.text))
            check_report_shape(output)
            usage = response.usage_metadata
            return output, (usage.prompt_token_count if usage else None)
        except errors.APIError as exc:
            if exc.code == 429:
                if quota_waits >= 2:
                    raise QuotaExhausted(str(exc)) from exc
                quota_waits += 1
                print(f"  429 received, waiting 65 s (retry {quota_waits}/2)...")
                time.sleep(65)
            elif exc.code is not None and exc.code >= 500:
                server_waits += 1
                if server_waits > MAX_SERVER_RETRIES:
                    raise ApiUnavailable(str(exc)) from exc
                wait = min(15 * 2 ** (server_waits - 1), MAX_WAIT_SECONDS)  # 15, 30, 60, 60, 60... s
                print(f"  {exc.code} server error, waiting {wait} s (retry {server_waits}/{MAX_SERVER_RETRIES})...")
                time.sleep(wait)
            else:
                raise  # 400/401/403/404: bad request, key or model id -> fix and rerun
        except ValueError as exc:  # JSON or validation problem (pydantic errors are ValueErrors)
            attempts += 1
            if attempts > 2:
                raise
            print(f"  invalid output ({exc}); retrying...")


def load_pending_table(split: str, only_ref: bool, labels=None) -> pd.DataFrame:
    df = pd.read_csv(SPLITS_DIR / f"{split}.csv")
    if only_ref:
        if "teacher_ref" not in df.columns:
            raise SystemExit("--only-ref is only valid for the test split")
        df = df[df["teacher_ref"] == 1]
    if labels:
        unknown = [name for name in labels if name not in CLASSES]
        if unknown:
            raise SystemExit(f"Unknown class names: {unknown}. Valid: {CLASSES}")
        df = df[df["label"].isin(labels)]
    # interleave classes so that any partial run stays balanced
    df = df.assign(rank=df.groupby("label").cumcount()).sort_values(["rank", "label"])
    return df.drop(columns="rank")


def load_done(path: Path) -> set:
    done = set()
    if path.exists():
        with path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue  # truncated last line after a crash: regenerate it
                done.add((record["split"], int(record["idx"])))
    return done


def show_reports(path: str) -> None:
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            print("=" * 80)
            print(f"{record['split']}/{record['idx']}  TRUE LABEL: {record['label']}  ({record['model']})")
            print(f"image: {image_path(record['split'], record['idx'])}")
            for lang in ("en", "fr"):
                print(f"--- {lang.upper()} ---")
                for finding in record[lang]["findings"]:
                    print(f"  - {finding}")
                print(f"  => {record[lang]['conclusion']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=["train", "val", "test"])
    parser.add_argument("--limit", type=int, default=None, help="max number of NEW reports in this run")
    parser.add_argument("--only-ref", action="store_true", help="test split: only the 160 teacher_ref images")
    parser.add_argument("--labels", help="comma-separated class names to keep (for prompt tests)")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--sleep", type=float, default=5.0, help="minimum seconds between two calls")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--schema", action=argparse.BooleanOptionalAction, default=None,
                        help="use response_schema (default: off for Gemma, on for Gemini)")
    parser.add_argument("--show", help="print the reports of a JSONL file and exit")
    args = parser.parse_args()

    if args.show:
        show_reports(args.show)
        return
    if not args.split:
        parser.error("--split is required")

    load_dotenv(ROOT / ".env")
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise SystemExit("GEMINI_API_KEY is missing in .env")
    client = genai.Client(api_key=api_key)
    use_schema = args.schema if args.schema is not None else not args.model.startswith("gemma")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists() and args.out.stat().st_size > 0:
        with args.out.open("rb") as f:  # make sure the file ends with a newline
            f.seek(-1, os.SEEK_END)
            needs_newline = f.read(1) != b"\n"
        if needs_newline:
            with args.out.open("a", encoding="utf-8") as f:
                f.write("\n")

    done = load_done(args.out)
    labels = args.labels.split(",") if args.labels else None
    table = load_pending_table(args.split, args.only_ref, labels)
    pending = [row for row in table.itertuples() if (row.split, int(row.idx)) not in done]
    if args.limit:
        pending = pending[: args.limit]
    print(f"model={args.model} schema={use_schema} out={args.out}")
    print(f"{len(done)} already done in the file, {len(pending)} to generate")

    generated = 0
    skipped = 0
    try:
        for n, row in enumerate(pending, 1):
            started = time.time()
            idx = int(row.idx)
            png_bytes = image_path(row.split, idx).read_bytes()
            try:
                output, prompt_tokens = generate_one(client, args.model, row.label, png_bytes, use_schema)
            except ValueError as exc:  # output stayed invalid: skip, it stays pending for a later run
                skipped += 1
                print(f"[{n}/{len(pending)}] {row.split}/{idx} {row.label} SKIPPED: {exc}")
                continue
            record = {
                "split": row.split,
                "idx": idx,
                "label": row.label,
                "model": args.model,
                **output.model_dump(),
                "prompt_tokens": prompt_tokens,
                "created_at": datetime.now(timezone.utc).isoformat(),
            }
            with args.out.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            generated += 1
            print(f"[{n}/{len(pending)}] {row.split}/{idx} {row.label} ok ({prompt_tokens} prompt tokens)")
            wait = args.sleep - (time.time() - started)
            if wait > 0:
                time.sleep(wait)
    except KeyboardInterrupt:
        print("\nInterrupted by user. Nothing is lost: rerun the same command to resume.")
    except (QuotaExhausted, ApiUnavailable) as exc:
        print(f"\nStopped: {exc}\nRerun the same command later (tomorrow for a daily quota) to resume.")
        print(f"Generated {generated} reports in this run.")
        sys.exit(2)
    print(f"Done: {generated} new reports, {skipped} skipped in this run, {len(done) + generated} in {args.out}")


if __name__ == "__main__":
    main()