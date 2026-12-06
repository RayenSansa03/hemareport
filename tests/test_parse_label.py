"""Unit tests for parse_label and sanity checks on the committed prediction files."""
import json
from collections import Counter
from pathlib import Path

import pytest

from src.common import CLASSES, parse_label

ROOT = Path(__file__).resolve().parents[1]
PRED_DIR = ROOT / "results" / "preds"


def make_output(label: str, lang: str = "en") -> str:
    """A well-formed model answer in the training format."""
    header = "FINDINGS:" if lang == "en" else "OBSERVATIONS :"
    conclusion = "CONCLUSION: Findings are consistent with a " + label + "."
    return f"LABEL: {label}\n{header}\n- The nucleus is round.\n- The cytoplasm is pale.\n{conclusion}"


def load_records(name: str) -> list:
    path = PRED_DIR / name
    if not path.exists():
        pytest.skip(f"{name} is not committed")
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


@pytest.mark.parametrize("lang", ["en", "fr"])
@pytest.mark.parametrize("label", list(CLASSES))
def test_well_formed_answer_is_parsed(label, lang):
    assert parse_label(make_output(label, lang)) == label


@pytest.mark.parametrize(
    "text, expected",
    [
        ("LABEL: neutrophil\nFINDINGS:\n- ...", "neutrophil"),
        ("label: Immature Granulocyte\n...", "immature_granulocyte"),
        ("LABEL: \u00e9osinophile\nOBSERVATIONS :", "eosinophil"),
        ("This looks like a platelet clump.", "platelet"),
        ("I cannot tell.", "unknown"),
        ("", "unknown"),
    ],
)
def test_known_cases(text, expected):
    assert parse_label(text) == expected


@pytest.mark.parametrize("text", ["   ", "The weather is nice today.", "LABEL:"])
def test_garbage_is_unknown(text):
    assert parse_label(text) == "unknown"


def test_label_line_wins_over_conclusion():
    text = "LABEL: monocyte\nCONCLUSION: Findings are consistent with a neutrophil."
    assert parse_label(text) == "monocyte"


@pytest.mark.parametrize("lang, expected", [("en", 0.960), ("fr", 0.9475)])
def test_hemareport_headline_accuracy(lang, expected):
    """Locks the reported test accuracy: it must not drift if the parser changes."""
    records = load_records(f"hemareport_{lang}.jsonl")
    correct = sum(parse_label(r["output"]) == r["label"] for r in records)
    assert correct / len(records) == pytest.approx(expected, abs=1e-9)


@pytest.mark.parametrize("lang", ["en", "fr"])
def test_hemareport_predictions_are_complete(lang):
    records = load_records(f"hemareport_{lang}.jsonl")
    assert len(records) == 400
    assert len({r["idx"] for r in records}) == 400
    assert set(Counter(r["label"] for r in records).values()) == {50}

