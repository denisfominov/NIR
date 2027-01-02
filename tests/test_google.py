import pytest

from backend.eval import google

HEAD = "system,company,place,date,grade,known,source,title\n"


@pytest.fixture
def systems(tmp_path, monkeypatch):
    """Две компании: по второй Google ничего не нашел."""
    (tmp_path / "google.csv").write_text(HEAD + "\n".join([
        "лента сервиса,a,1,2026-12-22,3,,РБК,Завод купил конкурента",
        "лента сервиса,a,2,2026-12-23,2,,ТАСС,Завод купил своего конкурента",
        "лента сервиса,b,1,2026-12-23,2,,РБК,Ставка выросла",
        "лента сервиса,b,2,2026-12-23,,,РБК,Рынок замер",
        "Google Новости,a,1,2026-12-24,3,,Дзен,Завод открыл новый цех",
        "Google Новости,a,2,2026-12-22,3,1,РБК,Завод купил конкурента",
        "Google Новости,b,,,,,,"]) + "\n", encoding="utf-8")
    monkeypatch.setattr(google, "LABELS", tmp_path / "google.csv")
    monkeypatch.setattr(google, "SAVED", tmp_path / "google.md")
    return google.read()


def test_news_of_another_day_gets_zero_only_when_dates_are_checked(systems):
    strict, loose = (google.scores(systems, google.GOOGLE, checked)[0] for checked in (True, False))
    assert strict < loose == pytest.approx(google.metrics.ndcg_at_k(["x", "y"], {"x": 3, "y": 3, "z": 2}, 10))


def test_company_without_news_stays_in_the_average_with_zero(systems):
    assert systems[google.GOOGLE]["b"] == []
    assert google.scores(systems, google.GOOGLE, True)[1] == 0
    assert google.scores(systems, google.OURS, True)[1] == 1


def test_two_stories_about_one_event_count_once(systems):
    assert google.events(systems[google.OURS]["a"], True) == 1


def test_page_counts_places_without_news_and_known_events(systems):
    text = google.write()
    assert "| Google Новости | 0.222 |" in text          # (3 / log2(3)) / (3 + 2 / log2(3)), вторая компания 0
    assert "без его ответа 1:" in text and "19 из 20" in text and "среди важных у 1 из 1" in text
