import numpy as np

from cn_alpr.ctc import greedy_decode, softmax, to_probabilities

CHARSET = ["_", "A", "B"]


def _one_hot(seq):
    probs = np.zeros((len(seq), len(CHARSET)), dtype=np.float64)
    for t, k in enumerate(seq):
        probs[t, k] = 1.0
    return probs


def test_greedy_decode_merges_repeats_and_blank():
    # A, blank, A, B, blank -> AAB
    res = greedy_decode(_one_hot([1, 0, 1, 2, 0]), CHARSET)
    assert res.text == "AAB"
    assert abs(res.confidence - 1.0) < 1e-9
    assert res.indices == [1, 1, 2]


def test_greedy_decode_repeat_without_blank():
    # A, A, blank, B -> AB
    res = greedy_decode(_one_hot([1, 1, 0, 2]), CHARSET)
    assert res.text == "AB"


def test_greedy_decode_empty_and_transpose():
    res = greedy_decode(_one_hot([0, 0, 0]), CHARSET)
    assert res.text == "" and res.confidence == 0.0
    probs = _one_hot([1, 0, 2]).T  # (C, T)
    res = greedy_decode(probs, CHARSET)
    assert res.text == "AB"


def test_to_probabilities_logits_and_probs():
    logits = np.array([[2.0, 0.0, -1.0]])
    probs = to_probabilities(logits)
    assert np.allclose(probs.sum(axis=-1), 1.0)
    assert probs.argmax() == 0
    probs2 = to_probabilities(softmax(logits))
    assert np.allclose(probs, probs2)
