"""Проверка стороны последствия: чего ждать от новости и как считаются ответы."""
from collections import Counter

from backend.company.load import load_profiles
from backend.eval import sides


def test_same_event_is_good_for_one_company_and_bad_for_another():
    expected = {(company, news): kind for part in sides.NEWS for company, news, _, kind in sides.pairs(part)}
    cheap_dollar, dear_oil = "0bdec6ceae40e3ed", "8c749eb2ef6a818e"
    assert (expected["k2tool", cheap_dollar], expected["phosagro", cheap_dollar]) == ("opportunity", "risk")
    assert (expected["aeroflot", dear_oil], expected["lukoil", dear_oil]) == ("risk", "opportunity")
    assert {company for company, _ in expected} <= set(load_profiles())


def test_answers_are_counted_by_side():
    assert [sides.mark(kind, "risk") for kind in ("risk", "both", "none", "opportunity")] == list(sides.MARKS)
    found = {("15–17.12", "нефть"): Counter({"верно": 2, "наоборот": 1}), ("15–17.12", "ставка"): Counter({"верно": 1})}
    lines = sides.table(found)
    assert "| 15–17.12 | нефть | 3 | 2 | 0 | 0 | 1 |" in lines and "| 15–17.12 | все | 4 | 3 | 0 | 0 | 1 |" in lines
