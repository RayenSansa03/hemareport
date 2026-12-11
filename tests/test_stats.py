from src.eval.stats import wilson_interval


def test_wilson():
    lo, hi = wilson_interval(3, 10)  # README: 11-60 %
    assert lo == __import__("pytest").approx(0.108, abs=0.005)
    assert hi == __import__("pytest").approx(0.603, abs=0.005)


def test_wilson_empty():
    assert wilson_interval(0, 0) == (0.0, 1.0)


def test_wilson_bounds():
    lo, hi = wilson_interval(10, 10)
    assert 0.0 <= lo <= hi <= 1.0
    assert hi == 1.0 or hi > 0.99
