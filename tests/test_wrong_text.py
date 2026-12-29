"""Проверка без новостей с чужим текстом: что убирается из лент и из разметки."""

from backend.eval import wrong_text


def test_news_with_wrong_text_leave_feeds_and_labels():
    assert wrong_text.without({"a": {"M1": ["x", "y"], "M3": ["y"]}}, {"y"}) == {"a": {"M1": ["x"], "M3": []}}
    assert wrong_text.without({"a": {"x": 0, "y": 3}}, {"y"}) == {"a": {"x": 0}}


def test_conclusions_hold_without_these_news():
    row = wrong_text.methods("test", {"unknown"})[0]
    assert row.startswith("M4 связи LLM и M1 BM25 | 0.731 | 0.620 | +0.111") and row.endswith("0.024")
