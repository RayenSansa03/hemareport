"""Shared constants and helpers for the whole HemaReport project."""
import re
import unicodedata

# Order = official BloodMNIST indices (0..7), checked in make_splits.py
CLASSES = [
    "basophil",
    "eosinophil",
    "erythroblast",
    "immature_granulocyte",
    "lymphocyte",
    "monocyte",
    "neutrophil",
    "platelet",
]

# French names are product data (used in FR reports), not code
FR_NAMES = {
    "basophil": "basophile",
    "eosinophil": "éosinophile",
    "erythroblast": "érythroblaste",
    "immature_granulocyte": "granulocyte immature",
    "lymphocyte": "lymphocyte",
    "monocyte": "monocyte",
    "neutrophil": "neutrophile",
    "platelet": "plaquette",
}

CLASS_LIST = ", ".join(CLASSES)

# IDENTICAL prompt for training and for every evaluated model (fair comparison).
PROMPTS = {
    "en": (
        "Analyze this peripheral blood smear single-cell image. "
        f"First line must be 'LABEL: <one of: {CLASS_LIST}>'. "
        "Then write a short morphology report in English with "
        "FINDINGS (bullet points) and CONCLUSION."
    ),
    "fr": (
        "Analyse cette image de cellule isolée de frottis sanguin. "
        f"La première ligne doit être 'LABEL: <un parmi : {CLASS_LIST}>'. "
        "Puis rédige un court compte rendu morphologique en français avec "
        "OBSERVATIONS (puces) et CONCLUSION."
    ),
}

DISCLAIMER = "Research / education only. Not a medical device. Not for clinical use."


def _normalize(text: str) -> str:
    """Lowercase, strip accents, turn spaces/hyphens into underscores."""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.strip().lower()
    return re.sub(r"[\s\-]+", "_", text)


# normalized alias -> canonical class (EN + FR names)
_ALIASES = {name: name for name in CLASSES}
for _cls, _fr in FR_NAMES.items():
    _ALIASES[_normalize(_fr)] = _cls
# longest aliases first, so a short name never shadows a longer one
_ALIASES_SORTED = sorted(_ALIASES, key=len, reverse=True)

_LABEL_RE = re.compile(r"LABEL\s*:\s*([^\n\r]+)", re.IGNORECASE)


def parse_label(text: str) -> str:
    """Return a canonical class name, or 'unknown' (counted as wrong).

    1) regex on 'LABEL: ...'
    2) otherwise search for a class name in the whole text (longest first)
    3) otherwise 'unknown'
    """
    if not text:
        return "unknown"
    match = _LABEL_RE.search(text)
    if match:
        candidate = _normalize(match.group(1))
        for alias in _ALIASES_SORTED:
            if alias in candidate:
                return _ALIASES[alias]
    flat_text = _normalize(text)
    for alias in _ALIASES_SORTED:
        if alias in flat_text:
            return _ALIASES[alias]
    return "unknown"


def classes_in_text(text: str) -> set:
    """Return the set of canonical classes mentioned in a text (English or French names)."""
    flat_text = _normalize(text or "")
    return {_ALIASES[alias] for alias in _ALIASES_SORTED if alias in flat_text}

if __name__ == "__main__":
    assert parse_label("LABEL: neutrophil\nFINDINGS:\n- ...") == "neutrophil"
    assert parse_label("label: Immature Granulocyte\n...") == "immature_granulocyte"
    assert parse_label("LABEL: éosinophile\nOBSERVATIONS :") == "eosinophil"
    assert parse_label("This looks like a platelet clump.") == "platelet"
    assert parse_label("I cannot tell.") == "unknown"
    assert parse_label("") == "unknown"
    print("common.py OK")
    print(PROMPTS["en"])
    print(PROMPTS["fr"])