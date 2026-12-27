"""Сколько новостей проверять: пересчет случайной части оценок на все новости и таблица."""
from backend.eval import depth, report

FIRST = [f"n{place}" for place in range(100)]


def sample_data() -> dict:
    """Одна компания. Первые 20 новостей оценены, на местах 21–40 десять прямых связей, из них оценены две."""
    scores = {news_id: 0.0 for news_id in FIRST} | {news_id: 2.0 for news_id in FIRST[:30]}
    return {"first": {"magnit": FIRST}, "base": {"magnit": {news_id: 100.0 - n for n, news_id in enumerate(FIRST)}},
            "scores": {"magnit": scores},
            "places": {"2, 10": [[31, 0.9]]},
            "grades": {"magnit": {"n20": 2, "n21": 0}}, "sample": [["magnit", "n20"], ["magnit", "n21"]]}


JUDGED = {"magnit": {news_id: 1 for news_id in FIRST[:20]}}


def test_unjudged_news_are_grouped_by_place_and_score():
    found = depth.strata(sample_data(), JUDGED)
    assert len(found[((20, 40), "связь прямая")]) == 10 and len(found[((20, 40), "посторонняя")]) == 10
    assert ((0, 20), "связь прямая") not in found


def test_sample_is_scaled_to_the_group():
    data = sample_data()
    assert depth.total(data, JUDGED, 20, 1) == (20, 0.0)
    count, error = depth.total(data, JUDGED, 40, 1)
    assert count == 25 and round(error, 2) == 3.16          # половина из десяти, sqrt(10 * 8 * 0,25 / 2)
    data["grades"]["magnit"]["n21"] = 1
    count, error = depth.total(data, JUDGED, 40, 1)
    assert count == 30 and error > 0                         # обе новости связаны, но остальные никто не оценивал


def test_first_ten_are_shown_before_all_news_are_checked():
    news = [{"id": news_id, "title": f"заголовок{n}", "score": 100.0 - n, "market": False, "level": "business",
             "why": []} for n, news_id in enumerate(FIRST)]
    scores = sample_data()["scores"]["magnit"]
    # у десятой новости балл 2 * 91, у непроверенных он не выше 2 * 90, а при границе 3 – не выше 3 * 60
    assert depth.settled(news, [], FIRST, scores, 2, 10) == (10, 1.0)
    assert depth.settled(news, [], FIRST, scores, 3, 10) == (40, 1.0)
    # одна новость поднялась больше, чем ждали
    assert depth.settled(news, [], FIRST, scores | {"n25": 3.0}, 2, 10) == (10, 0.9)
    # сорока новостей в ленте нет
    assert depth.settled(news, [], FIRST, scores, 2, 40) == (100, 1.0)


def test_table_has_every_depth(monkeypatch, tmp_path):
    monkeypatch.setattr(report, "RESULTS", tmp_path)
    tops = {depth.PLAIN: {"magnit": ["n0", "n20"]}, depth.QUOTES: {"magnit": ["n20", "n0"]}}
    text = depth.write(sample_data(), JUDGED, tops)
    assert "| 20 | 13 | 20.0 | 20.0 ± 0.0 | 0.0 ± 0.0 |" in text and "| 100 | 65 | 30.0 | 25.0 ± 6.2 |" in text
    assert "| 2, 10 | 31 | 31 | 90% |" in text
    assert (tmp_path / "depth.md").read_text(encoding="utf-8") == text
