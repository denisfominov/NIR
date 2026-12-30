"""Порог по оценкам человека: веса выборки, потерянные важные новости и посторонние среди показанных."""

from backend.eval import fit


def row(company, layer, score, grade, weight=1.0):
    return {"company": company, "layer": layer, "score": score, "grade": grade, "weight": weight}


def test_limit_removes_alien_news_and_counts_lost_important_ones():
    rows = [row("a", "верх", 2.0, 2), row("a", "граница", 0.05, 0, weight=3.0), row("a", "отброшено", 0.0, 0),
            row("b", "верх", 1.5, 0), row("b", "граница", 0.3, 2)]
    assert fit.alien(rows, 0.02) == [0.75, 0.5] and fit.alien(rows, 0.1) == [0.0, 0.5]
    assert fit.lost(rows, 0.1) == 0 and fit.lost(rows, 0.5) == 0.5


def test_chosen_limit_holds_on_companies_left_for_the_check():
    rows = [one for one in fit.read() if one["held"]]
    before, after = fit.alien(rows, 0.02), fit.alien(rows, 0.1)
    assert len(rows) == 101 and fit.lost(rows, 0.1) == 0 and sum(after) < sum(before)


def test_human_agrees_with_the_first_grades():
    """Каппа судьи с человеком 0,42 и 0,54: до согласия человека с самим собой ей далеко."""
    found = fit.repeated(draws=200)
    assert (found["pairs"], found["same"], found["important"]) == (45, 37, 43)
    assert found["interval"][0] < found["kappa"] < found["interval"][1] and round(found["kappa"], 2) == 0.89
