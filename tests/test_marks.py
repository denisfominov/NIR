import shutil

from backend.eval import marks


def news(news_id, score, fact, day=25):
    return {"id": news_id, "at": f"2026-12-{day}T12:00:00+00:00", "score": score, "context": 1.0, "facts": [fact]}


def test_marks_lower_the_fact_that_brings_unimportant_news():
    rate, own = "topic:key_rate", "name"
    later = [news("a", 2.0, rate), news("b", 1.9, own), news("c", 1.8, rate)]
    earlier = [news("d", 1.0, rate, 24), news("e", 1.0, own, 24)]
    grades = {"a": 0, "b": 3, "c": 1, "d": 0, "e": 3}
    without, taught = marks.ndcg(later, [], grades), marks.ndcg(later, earlier, grades)
    assert without < taught < 1.0                      # у «a» и «c» факт один, между собой отметки их не переставят
    assert marks.by_day(earlier + later, grades) == (without, taught)
    assert marks.by_day(earlier, grades) is None                  # за второй день упорядочивать нечего


def test_saved_table_matches_the_grades(tmp_path, monkeypatch):
    text = marks.SAVED.with_suffix(".md").read_text(encoding="utf-8")
    shutil.copy(marks.SAVED, tmp_path)
    monkeypatch.setattr(marks, "SAVED", tmp_path / marks.SAVED.name)
    assert marks.write() == text
