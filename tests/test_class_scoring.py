import math

import pytest

torch = pytest.importorskip("torch")

from src.eval.class_scoring import tail_logprobs  # noqa: E402


def test_tail_logprobs_indexing():
    # B=2 rows, T=5 tokens (left padded), n=3 last positions kept, vocab of 4.
    dists = [
        [0.5, 0.25, 0.125, 0.125],   # sliced position 0
        [0.1, 0.2, 0.3, 0.4],        # sliced position 1
        [0.7, 0.1, 0.1, 0.1],        # sliced position 2 (last): predicts beyond the sequence
    ]
    logits = torch.log(torch.tensor(dists)).unsqueeze(0).repeat(2, 1, 1)  # (2, 3, 4), already normalised
    input_ids = torch.tensor([
        [9, 9, 9, 1, 3],   # row 0: last 2 tokens are the class tokens: 1 then 3
        [9, 9, 9, 9, 0],   # row 1: last token is the class token: 0
    ])
    out = tail_logprobs(logits, input_ids, [2, 1])
    # token at position T-j is predicted by sliced position n-j-1
    assert out[0] == pytest.approx(math.log(0.25) + math.log(0.4))
    assert out[1] == pytest.approx(math.log(0.1))


def test_tail_logprobs_rejects_too_short_window():
    logits = torch.zeros(1, 2, 4)
    input_ids = torch.zeros(1, 5, dtype=torch.long)
    with pytest.raises(ValueError):
        tail_logprobs(logits, input_ids, [2])  # needs a window of at least k + 1 = 3 positions
