"""Контрольный набор: какая разница в ответах считается допустимой."""
from backend.eval import control

OLD = {"context": {f"n{i}": 2.0 for i in range(30)}, "impact": {f"n{i}": {"kind": "risk"} for i in range(15)}}


def test_same_answers_pass():
    passed, text = control.compare(OLD, OLD)
    assert passed and "порог показа перешли 0 из 30" in text and "у 15 из 15" in text


def test_news_that_cross_a_threshold_break_the_limit():
    one = OLD | {"context": OLD["context"] | {"n0": 0.9}}
    assert control.compare(one, OLD)[0]
    assert not control.compare(OLD | {"context": OLD["context"] | {"n0": 0.9, "n1": 0.9}}, OLD)[0]


def test_changed_kind_of_impact_breaks_the_limit():
    changed = {f"n{i}": {"kind": "none"} for i in range(3)}
    assert not control.compare(OLD | {"impact": OLD["impact"] | changed}, OLD)[0]
