"""Abstention: answer `uncertain` when the model's class confidence is too low.

The confidence is the probability of the predicted class among the 8 classes,
computed from the class log-probabilities (see class_scoring.score_classes).
This is a post-hoc wrapper: it needs no retraining.
"""
import json
import math

from src.common import CLASSES

UNCERTAIN_TEXT = {
    "en": (
        "LABEL: uncertain\n\n"
        "The model is not confident enough to describe this image. "
        "Please have it reviewed by an expert."
    ),
    "fr": (
        "LABEL: uncertain\n\n"
        "Le modèle n'est pas assez sûr pour décrire cette image. "
        "Merci de la faire relire par un expert."
    ),
}


def class_probs(logprobs: dict) -> dict:
    """Softmax over the 8 classes. A -inf log-probability gives probability 0."""
    missing = [c for c in CLASSES if c not in logprobs]
    if missing:
        raise ValueError(f"Missing class log-probabilities: {missing}")
    values = [float(logprobs[c]) for c in CLASSES]
    if any(math.isnan(v) for v in values):
        raise ValueError("NaN in class log-probabilities")
    top = max(values)
    if top == -math.inf:
        raise ValueError("All class log-probabilities are -inf")
    weights = [math.exp(v - top) for v in values]
    total = sum(weights)
    return {c: w / total for c, w in zip(CLASSES, weights)}


def confidence(logprobs: dict) -> tuple:
    """(most likely class, its probability). Ties follow the order of CLASSES."""
    probs = class_probs(logprobs)
    best = max(CLASSES, key=lambda c: probs[c])  # max keeps the first of equal values
    return best, probs[best]


def choose_threshold(calib: list, indomain_conf: list, min_coverage: float = 0.90) -> float:
    """Pick the answering threshold from calibration data only.

    calib: (is_correct, confidence) for the external calibration images.
    indomain_conf: confidences on in-domain validation images; at least
    `min_coverage` of them must stay answered (confidence >= threshold).
    Returns the valid candidate with the best accuracy when answering on calib;
    ties go to the lowest threshold (most coverage).
    """
    if not calib or not indomain_conf:
        raise ValueError("Need non-empty calibration and in-domain confidences")
    best_t, best_acc = None, -1.0
    for t in sorted({c for _, c in calib} | set(indomain_conf)):
        coverage = sum(c >= t for c in indomain_conf) / len(indomain_conf)
        if coverage < min_coverage - 1e-9:
            continue
        answered = [ok for ok, c in calib if c >= t]
        if not answered:
            continue
        acc = sum(answered) / len(answered)
        if acc > best_acc + 1e-12:  # strict: the first (lowest) threshold wins ties
            best_t, best_acc = t, acc
    if best_t is None:
        raise ValueError(f"No threshold keeps in-domain coverage >= {min_coverage}")
    return best_t


def abstention_metrics(correct: list, conf: list, threshold: float) -> dict:
    """Coverage, accuracy when answering, and share of wrong answers that were caught."""
    n = len(correct)
    answered = [ok for ok, c in zip(correct, conf) if c >= threshold]
    wrong = [c for ok, c in zip(correct, conf) if not ok]
    return {
        "n": n,
        "n_answered": len(answered),
        "coverage": len(answered) / n if n else 0.0,
        "acc_answered": sum(answered) / len(answered) if answered else None,
        "wrong_caught_share": (sum(c < threshold for c in wrong) / len(wrong)) if wrong else None,
    }


def apply_abstention(record: dict, threshold: float) -> dict:
    """Copy of a score record with confidence, answered, pred_final and output_final."""
    _, conf = confidence(record["logprobs"])
    answered = conf >= threshold
    out = dict(record)
    out["confidence"] = conf
    out["answered"] = answered
    out["pred_final"] = record["pred"] if answered else "uncertain"
    out["output_final"] = record["output"] if answered else UNCERTAIN_TEXT[record["lang"]]
    return out


def decide(logprobs: dict, threshold: float) -> dict:
    """One live decision: the best class, its confidence, and whether the model answers."""
    best, conf = confidence(logprobs)
    return {"best": best, "confidence": conf, "answered": conf >= threshold}


def load_thresholds(path) -> dict:
    """{'en': t, 'fr': t} from a JSON file shaped {"thresholds": {"en": ..., "fr": ...}}."""
    with open(path, encoding="utf-8") as f:
        thresholds = json.load(f).get("thresholds", {})
    missing = [lang for lang in ("en", "fr") if lang not in thresholds]
    if missing:
        raise ValueError(f"No abstention threshold for: {missing}")
    return {lang: float(thresholds[lang]) for lang in ("en", "fr")}
