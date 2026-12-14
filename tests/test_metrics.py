import math

import pytest

from backend.eval.metrics import bootstrap_interval, dcg, ndcg_at_k, precision_at_k, recall_at_k


def test_dcg_discounts_by_position():
    assert dcg([3, 2, 1]) == pytest.approx(3 + 2 / math.log2(3) + 1 / 2)


def test_ndcg_counted_by_hand():
    judgments = {"a": 3, "b": 0, "c": 2, "d": 3}
    # DCG ленты a, b, c: 3/1 + 0 + 2/2 = 4. Идеальная лента d, a, c: 3 + 3/log2(3) + 2/2
    expected = 4 / (3 + 3 / math.log2(3) + 1)
    assert ndcg_at_k(["a", "b", "c"], judgments, k=3) == pytest.approx(expected)
    assert expected == pytest.approx(0.6788, abs=1e-4)


def test_ideal_ranking_gives_one():
    judgments = {"a": 1, "b": 3, "c": 2}
    assert ndcg_at_k(["b", "c", "a"], judgments) == pytest.approx(1.0)


def test_unjudged_news_counts_as_irrelevant():
    judgments = {"a": 3}
    assert ndcg_at_k(["x", "a"], judgments) == pytest.approx(1 / math.log2(3))


def test_ndcg_is_zero_without_relevant_news():
    assert ndcg_at_k(["a", "b"], {"a": 0, "b": 0}) == 0.0
    assert ndcg_at_k(["a"], {}) == 0.0


def test_ndcg_looks_only_at_top_k():
    judgments = {"a": 0, "b": 0, "c": 3}
    assert ndcg_at_k(["a", "b", "c"], judgments, k=2) == 0.0


def test_precision_counts_grades_two_and_three():
    judgments = {"a": 3, "b": 1, "c": 2, "d": 0}
    assert precision_at_k(["a", "b", "c", "d"], judgments, k=4) == 0.5
    # короткая лента не дополняется: две релевантные из десяти мест
    assert precision_at_k(["a", "c"], judgments, k=10) == 0.2


def test_recall_over_relevant_news_of_company():
    judgments = {"a": 3, "b": 2, "c": 1, "d": 2}
    assert recall_at_k(["a", "c", "x"], judgments, k=50) == pytest.approx(1 / 3)
    assert recall_at_k(["a"], {"a": 1}) == 0.0


def test_bootstrap_interval_contains_mean_and_repeats_with_seed():
    values = [0.2, 0.4, 0.5, 0.6, 0.9, 0.3, 0.7]
    low, high = bootstrap_interval(values, samples=2000, seed=1)
    assert low < sum(values) / len(values) < high
    assert bootstrap_interval(values, samples=2000, seed=1) == (low, high)


def test_bootstrap_of_constant_values_is_a_point():
    assert bootstrap_interval([0.5] * 5, samples=500) == (0.5, 0.5)


def test_bootstrap_needs_values():
    with pytest.raises(ValueError):
        bootstrap_interval([])
