import math
import random

import numpy as np
import pytest
from sklearn.metrics import ndcg_score

from backend.eval.metrics import (
    bootstrap_interval,
    dcg,
    detectable_difference,
    holm,
    ndcg_at_k,
    paired_bootstrap_difference,
    paired_permutation_test,
    precision_at_k,
)


def test_dcg_discounts_by_position():
    assert dcg([3, 2, 1]) == pytest.approx(3 + 2 / math.log2(3) + 1 / 2)


def test_ndcg_counted_by_hand():
    judgments = {"a": 3, "b": 0, "c": 2, "d": 3}
    # DCG ленты a, b, c: 3/1 + 0 + 2/2 = 4. Идеальная лента d, a, c: 3 + 3/log2(3) + 2/2
    expected = 4 / (3 + 3 / math.log2(3) + 1)
    assert ndcg_at_k(["a", "b", "c"], judgments, k=3) == pytest.approx(expected)
    assert expected == pytest.approx(0.6788, abs=1e-4)


def test_ndcg_agrees_with_sklearn():
    rng = random.Random(0)
    news = [f"n{i}" for i in range(30)]
    for _ in range(20):
        grades = {one: rng.choice([0, 0, 1, 2, 3]) for one in news}
        ranking = rng.sample(news, 15)
        scores = [len(ranking) - ranking.index(one) if one in ranking else 0 for one in news]
        assert ndcg_at_k(ranking, grades, 10) == pytest.approx(ndcg_score([list(grades.values())], [scores], k=10))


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


def test_permutation_test_sees_consistent_gain():
    better = [0.6, 0.7, 0.55, 0.8, 0.65, 0.7, 0.6, 0.75, 0.68, 0.72]
    worse = [value - 0.1 for value in better]
    # все 10 разниц одного знака: точный p-value = 2 / 2**10, приближение не может быть меньше 1 / (samples + 1)
    assert paired_permutation_test(better, worse, samples=5000) < 0.01


def test_permutation_test_moves_a_group_as_one():
    better, worse = [0.9] * 6, [0.5] * 6
    alone = paired_permutation_test(better, worse)
    assert paired_permutation_test(better, worse, groups=list("абвгде")) == alone < 0.05
    assert paired_permutation_test(better, worse, groups=list("аааббб")) > 0.4    # из двух групп много не узнать


def test_permutation_test_without_difference():
    values = [0.3, 0.5, 0.7, 0.4]
    assert paired_permutation_test(values, values, samples=1000) == 1.0


def test_permutation_test_mixed_signs_is_not_significant():
    first = [0.5, 0.4, 0.6, 0.3, 0.55, 0.45]
    second = [0.4, 0.5, 0.5, 0.4, 0.45, 0.55]
    assert paired_permutation_test(first, second, samples=2000) > 0.3


def test_permutation_test_repeats_with_seed_and_checks_input():
    a, b = [0.1, 0.4, 0.3], [0.2, 0.2, 0.1]
    assert paired_permutation_test(a, b, seed=3) == paired_permutation_test(a, b, seed=3)
    with pytest.raises(ValueError):
        paired_permutation_test([0.1], [0.1, 0.2])
    with pytest.raises(ValueError):
        paired_permutation_test([], [])


def test_paired_bootstrap_difference_is_centered_on_mean_difference():
    first, second = [0.6, 0.7, 0.8, 0.5], [0.4, 0.6, 0.6, 0.5]
    mean, low, high = paired_bootstrap_difference(first, second, samples=2000)
    assert mean == pytest.approx(0.125)
    assert 0.0 <= low < mean < high <= 0.2
    assert paired_bootstrap_difference(first, first, samples=200) == (0.0, 0.0, 0.0)


def test_holm_adjusts_sorted_p_values_and_keeps_order():
    adjusted = holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adjusted == {"a": pytest.approx(0.03), "c": pytest.approx(0.06), "b": pytest.approx(0.06)}
    assert holm({"a": 0.6, "b": 0.9}) == {"a": 1.0, "b": 1.0}


def test_detectable_difference_shrinks_with_more_companies():
    rng = np.random.default_rng(0)
    first, second = rng.normal(0.5, 0.2, 100), rng.normal(0.5, 0.2, 100)
    few, many = (detectable_difference(first[:n], second[:n]) for n in (24, 96))
    assert many == pytest.approx(few / 2, rel=0.25)       # растет как 1 / sqrt(n)
    assert math.isnan(detectable_difference([0.5], [0.4]))
