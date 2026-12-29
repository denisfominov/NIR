import pytest

from backend.eval import other_metrics
from backend.eval.other_metrics import average_precision, compare, recall, reciprocal_rank

GRADES = {"a": 1, "b": 2, "c": 0, "d": 3, "e": 2}


def test_metrics_counted_by_hand():
    ranking = ["a", "b", "c", "d"]                          # важные на втором и четвертом местах, «e» не найдена
    assert reciprocal_rank(ranking, GRADES) == 1 / 2
    assert average_precision(ranking, GRADES) == pytest.approx((1 / 2 + 2 / 4) / 3)
    assert recall(ranking, GRADES) == pytest.approx(2 / 3)
    assert reciprocal_rank(["a", "c"], GRADES) == average_precision(["a", "c"], GRADES) == 0


def test_companies_without_important_news_are_left_out_of_binary_metrics():
    grades = {"one": GRADES, "two": {"x": 1}}
    found = compare({"one": ["d", "b"], "two": ["x"]}, {"one": ["c", "a"], "two": ["y"]}, grades)
    rows = {row[0]: row for row in found}
    assert rows["nDCG@10"][-1] == 2 and rows["MAP@10"][-1] == 1
    assert rows["MRR, место первой важной"][1:4] == (1.0, 0.0, 1.0)
    assert rows["доля новостей о компании"][1] == pytest.approx(0.15)


def test_main_metric_is_the_same_as_in_the_report():
    """nDCG@10 здесь и в основных таблицах считается по одним лентам и оценкам."""
    found = other_metrics.results()
    test, fresh = (rows[0] for rows in found.values())
    assert [round(value, 3) for value in (*test[1:3], *fresh[1:3])] == [0.731, 0.620, 0.880, 0.598]
