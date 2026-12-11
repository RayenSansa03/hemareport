import math

import pytest

from src.common import CLASSES
from src.eval.compare_models import mcnemar_exact
from src.eval.stats import wilson_interval
from src.eval.v2_report import build_markdown, compare_runs, evaluate_run


def rec(part, key, correct, conf, label="basophil", lang="en"):
    """A score record whose predicted class has probability `conf`."""
    pred = label if correct else "monocyte"
    rest = (1 - conf) / (len(CLASSES) - 1)
    logprobs = {c: math.log(conf if c == pred else rest) for c in CLASSES}
    return {"part": part, "key": str(key), "label": label, "lang": lang, "run": "r",
            "output": f"LABEL: {pred}", "pred": pred, "logprobs": logprobs}


VAL = [rec("val", i, True, 0.95) for i in range(10)]
CALIB = [rec("ext_calib", i, ok, c) for i, (ok, c) in enumerate(
    [(True, 0.9), (True, 0.8), (False, 0.5), (False, 0.4)])]
EXT_TEST_SPEC = [(True, 0.9), (True, 0.85), (True, 0.7), (False, 0.9), (False, 0.6),
                 (False, 0.5), (True, 0.95), (True, 0.4), (False, 0.3), (True, 0.99)]
EXT_TEST = [rec("ext_test", i, ok, c) for i, (ok, c) in enumerate(EXT_TEST_SPEC)]


def test_threshold_chosen_without_ext_test():
    base = evaluate_run(VAL + CALIB + EXT_TEST)
    flipped = [rec("ext_test", i, not ok, 0.5) for i, (ok, _) in enumerate(EXT_TEST_SPEC)]
    other = evaluate_run(VAL + CALIB + flipped)
    assert base["threshold"] == pytest.approx(0.8)
    assert other["threshold"] == base["threshold"]


def test_evaluate_run_numbers():
    out = evaluate_run(VAL + CALIB + EXT_TEST)
    part = out["parts"]["ext_test"]
    assert part["n"] == 10 and part["correct"] == 6
    assert part["accuracy"] == pytest.approx(0.6)
    assert part["ci"] == pytest.approx(wilson_interval(6, 10))
    assert part["n_answered"] == 5
    assert part["coverage"] == pytest.approx(0.5)
    assert part["acc_answered"] == pytest.approx(0.8)
    assert part["wrong_caught_share"] == pytest.approx(0.75)
    assert out["val_coverage"] == pytest.approx(1.0)


def test_shift_part_reports_unshifted_accuracy_on_same_keys():
    test_part = [rec("test", i, i < 8, 0.95) for i in range(10)]   # 8/10 right
    shifted = [rec("shift_warm", i, i < 4, 0.95) for i in range(5)]  # keys 0-4: 4/5 right
    out = evaluate_run(VAL + CALIB + EXT_TEST + test_part + shifted)
    part = out["parts"]["shift_warm"]
    assert part["accuracy"] == pytest.approx(0.8)
    assert part["acc_unshifted"] == pytest.approx(1.0)  # keys 0-4 are all right in `test`


def test_compare_runs_mcnemar():
    a = [rec("ext_test", i, True, 0.9) for i in range(10)]
    b = [rec("ext_test", i, i >= 6, 0.9) for i in range(10)]  # b wrong on keys 0-5
    out = compare_runs(a, b, "ext_test")
    assert out["n"] == 10
    assert out["only_a_right"] == 6 and out["only_b_right"] == 0
    assert out["mcnemar_p"] == pytest.approx(mcnemar_exact(6, 0))


def test_compare_runs_key_mismatch_raises():
    a = [rec("ext_test", i, True, 0.9) for i in range(10)]
    b = [rec("ext_test", i, True, 0.9) for i in range(9)]
    with pytest.raises(ValueError, match="key"):
        compare_runs(a, b, "ext_test")


def test_markdown_has_all_rows():
    one = evaluate_run(VAL + CALIB + EXT_TEST)
    results = {"v1": {"en": one, "fr": one}}
    text = build_markdown(results)
    assert "v1 + abstention" in text and "| v1 |" in text
    assert "v2" not in text
    results["v2"] = {"en": one, "fr": one}
    text = build_markdown(results)
    for row in ("| v1 |", "| v1 + abstention |", "| v2 |", "| v2 + abstention |"):
        assert row in text
