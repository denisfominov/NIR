"""Проверка персонализации: чьи ленты и порядки поиска сравниваются и как считаются таблицы."""
from datetime import UTC, datetime
from types import SimpleNamespace

from backend import vocabulary
from backend.company.load import load_profiles
from backend.eval import personal, report


def test_every_company_has_a_neighbour_and_never_itself():
    profiles = load_profiles()
    near, close = personal.neighbours(profiles), personal.neighbours(profiles, 2)
    assert all(others and key not in others for key, others in near.items())
    assert near["magnit"] == ["lenta"] and near["nornickel"] == ["polyus", "severstal"]
    assert close["nornickel"] == ["severstal"] and close["aeroflot"] == []


def test_common_feed_sums_scores_of_all_companies(monkeypatch):
    scores = {"a": {"x": 3.0, "y": 2.0}, "b": {"y": 2.0, "z": 1.0}}
    monkeypatch.setattr(personal, "rank", lambda company, items, now, k: [
        SimpleNamespace(news_id=news, score=score) for news, score in scores[company].items()])
    assert personal.common_feed({"a": "a", "b": "b"}, [1, 2, 3], None, k=2) == ["y", "x"]


def test_feed_of_a_neighbour_is_judged_for_the_reader(monkeypatch, tmp_path):
    """Новость соседа важна или нет для той компании, которой показали ленту. Две ленты соседей усредняются."""
    monkeypatch.setattr(report, "RESULTS", tmp_path)
    profiles = {key: load_profiles()[key] for key in ("nornickel", "polyus", "severstal")}
    lists = {key: [key] for key in profiles}
    runs = {"methods": {(key, "w"): {report.REFERENCE: ids} for key, ids in lists.items()},
            "ablation": {(key, "w"): {"M3 без названия компании": ids} for key, ids in lists.items()}}
    found = personal.feeds(profiles, runs, ["common"])
    assert found[personal.NEIGHBOUR]["nornickel"] == [["polyus"], ["severstal"]]
    judged = {key: {key: 3} for key in profiles}
    assert personal.known_of(found, judged, {}) == (judged, 0, 9)        # у каждой компании нет трех оценок из четырех
    new = {"nornickel": {"polyus": 3, "severstal": 0, "common": 0, "found by search": 3}}    # последней в лентах нет
    text = personal.write(profiles, found, judged, new)
    assert "| Норникель | Полюс, Северсталь | 0.61 | 0.61 | 0.00 | 0.31 |" in text
    assert "| общая для всех компаний | 0.000" in text and "пар без оценки: 6" in text
    assert "компаний 2: своя лента 0.807, лента конкурента 0.000" in text


def test_every_topic_has_a_query():
    assert set(personal.QUERIES) == set(vocabulary.load()["topics"])


def test_search_puts_news_of_the_company_first():
    """Обе новости отвечают на запрос. С множителем компании выше та, где назван ее металл."""
    rest = {"summary": "", "body": "", "url": "https://rbc.ru/1", "source": "РБК", "source_id": "rbc",
            "published_at": "2026-12-17T10:00:00+00:00", "fetched_at": "2026-12-17T10:00:00+00:00"}
    titles = {"any": "Экспорт вырос", "ours": "Экспорт никеля и палладия вырос по итогам года"}
    items = [{"id": news_id, "title": title, **rest} for news_id, title in titles.items()]
    company = load_profiles()["nornickel"]
    found = personal.searches(company, items, datetime(2026, 12, 18, tzinfo=UTC))["экспорт"]
    assert found[personal.WITH] == ["ours", "any"] and found[personal.WITHOUT] == ["any", "ours"]
    assert found["found"] == 2 and set(found["titled"]) == {"any", "ours"}


def test_search_table_compares_orders_of_the_same_news():
    found = {"found": 2, "titled": [], personal.WITH: ["a", "b"], personal.WITHOUT: ["b", "a"]}
    asked = {"magnit": {"спрос": {**found, "titled": ["a"]}, "инфляция": found}, "lenta": {"спрос": found}}
    judged, new = {"magnit": {"a": 3}, "lenta": {"a": 0, "b": 0}}, {"magnit": {"b": 0, "in feeds only": 3}}
    text = "\n".join(personal.search_table(asked, judged, new))
    assert "Запросов 3" in text and "2 из них, компаний 1" in text and "судьи: 1, пар без оценки: 0" in text
    assert f"| {personal.WITH} | 1.000" in text and f"| {personal.WITHOUT} | 0.631" in text
    assert text.count("| 2 | 50% | 25% |") == 2                          # важных, не о компании, запрос в заголовке
