import math

import pytest

from src.common import CLASSES, classes_in_text
from src.eval.abstain import (
    UNCERTAIN_TEXT,
    abstention_metrics,
    apply_abstention,
    choose_threshold,
    class_probs,
    confidence,
)


def logprobs(**overrides) -> dict:
    values = {c: -5.0 for c in CLASSES}
    values.update(overrides)
    return values


def test_class_probs_sum_to_one():
    probs = class_probs(logprobs(basophil=-0.5))
    assert set(probs) == set(CLASSES)
    assert sum(probs.values()) == pytest.approx(1.0)


def test_confidence_multitoken_class():
    cls, conf = confidence(logprobs(immature_granulocyte=-0.1))
    assert cls == "immature_granulocyte"
    assert conf > 0.9


def test_confidence_tie_follows_class_order():
    cls, conf = confidence({c: -2.0 for c in CLASSES})
    assert cls == CLASSES[0]
    assert conf == pytest.approx(1 / len(CLASSES))


def test_missing_class_raises():
    values = logprobs()
    del values["platelet"]
    with pytest.raises(ValueError, match="platelet"):
        class_probs(values)


def test_neg_inf_is_zero_prob():
    probs = class_probs(logprobs(monocyte=-math.inf))
    assert probs["monocyte"] == 0.0
    assert sum(probs.values()) == pytest.approx(1.0)


def test_all_nan_or_all_neg_inf_raises():
    with pytest.raises(ValueError):
        class_probs({c: math.nan for c in CLASSES})
    with pytest.raises(ValueError):
        class_probs({c: -math.inf for c in CLASSES})


def test_single_nan_raises():
    with pytest.raises(ValueError):
        class_probs(logprobs(basophil=math.nan))


def test_choose_threshold_respects_coverage():
    calib = [(True, 0.9), (True, 0.8), (False, 0.6), (False, 0.5), (True, 0.4)]
    indomain = [0.95] * 8 + [0.7, 0.3]
    # t=0.8 would also give accuracy 1.0 but cuts in-domain coverage to 0.8
    assert choose_threshold(calib, indomain, min_coverage=0.90) == pytest.approx(0.7)


def test_choose_threshold_tie_goes_to_lowest():
    calib = [(True, 0.9), (True, 0.8)]
    indomain = [0.95] * 10
    assert choose_threshold(calib, indomain) == pytest.approx(0.8)


def test_choose_threshold_raises_when_impossible():
    with pytest.raises(ValueError):
        choose_threshold([], [0.9] * 10)
    with pytest.raises(ValueError):
        choose_threshold([(True, 0.9)], [])
    with pytest.raises(ValueError):
        choose_threshold([(True, 0.9)], [0.9] * 10, min_coverage=1.01)


def test_metrics():
    out = abstention_metrics([True, True, False, False], [0.9, 0.4, 0.8, 0.3], threshold=0.5)
    assert out["n"] == 4
    assert out["n_answered"] == 2
    assert out["coverage"] == 0.5
    assert out["acc_answered"] == 0.5
    assert out["wrong_caught_share"] == 0.5


def test_metrics_edge_cases():
    nothing = abstention_metrics([True, False], [0.2, 0.1], threshold=0.9)
    assert nothing["n_answered"] == 0 and nothing["acc_answered"] is None
    no_wrong = abstention_metrics([True, True], [0.9, 0.8], threshold=0.5)
    assert no_wrong["wrong_caught_share"] is None


def test_uncertain_text_has_no_class_name():
    for lang in ("en", "fr"):
        assert UNCERTAIN_TEXT[lang].startswith("LABEL: uncertain")
        assert classes_in_text(UNCERTAIN_TEXT[lang]) == set()


def test_apply_abstention_above_and_below():
    record = {
        "lang": "fr", "output": "LABEL: basophil\n...", "pred": "basophil",
        "logprobs": logprobs(basophil=-0.05),
    }
    kept = apply_abstention(record, threshold=0.5)
    assert kept["answered"] is True
    assert kept["pred_final"] == "basophil"
    assert kept["output_final"] == record["output"]

    flat = dict(record, logprobs={c: -2.0 for c in CLASSES})
    dropped = apply_abstention(flat, threshold=0.5)
    assert dropped["answered"] is False
    assert dropped["pred_final"] == "uncertain"
    assert dropped["output_final"] == UNCERTAIN_TEXT["fr"]
    assert "answered" not in record  # input is not mutated


# ---- demo: one decision from the class log-probabilities ----
def test_decide_answers_above_threshold():
    from src.eval.abstain import decide

    d = decide(logprobs(monocyte=-0.01), threshold=0.9)
    assert d["best"] == "monocyte" and d["answered"] is True
    assert d["confidence"] > 0.9


def test_decide_abstains_below_threshold():
    from src.eval.abstain import decide

    d = decide(logprobs(monocyte=-1.0, lymphocyte=-1.1), threshold=0.95)
    assert d["answered"] is False
    assert d["best"] == "monocyte"  # kept, so the demo can say what it would have answered


def test_decide_equal_to_threshold_answers():
    from src.eval.abstain import decide

    conf = confidence(logprobs(monocyte=-0.5))[1]
    assert decide(logprobs(monocyte=-0.5), threshold=conf)["answered"] is True


def test_load_thresholds_reads_both_languages(tmp_path):
    import json

    from src.eval.abstain import load_thresholds

    path = tmp_path / "abstention.json"
    path.write_text(json.dumps({"thresholds": {"en": 0.9, "fr": 0.8}}), encoding="utf-8")
    assert load_thresholds(path) == {"en": 0.9, "fr": 0.8}


def test_load_thresholds_rejects_missing_language(tmp_path):
    import json

    from src.eval.abstain import load_thresholds

    path = tmp_path / "abstention.json"
    path.write_text(json.dumps({"thresholds": {"en": 0.9}}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_thresholds(path)
