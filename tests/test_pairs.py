from contextlib import closing

from backend.company import store
from backend.service import feedback, pairs
from tests.test_feed_api import COMPANY, Reading, client, model, wait  # noqa: F401 – client и model подключаются как фикстуры


def test_earlier_scores_are_kept_by_company_and_news(tmp_path):
    changed = COMPANY.model_copy(update={"description": "Другое описание"})
    with closing(feedback.connect(tmp_path / "feedback.db")) as conn:
        assert pairs.remember(conn, COMPANY, ["a", "b"], {"a": 2.0}) == {}
        assert pairs.remember(conn, COMPANY, ["a", "b"], {"a": 2.0}) == {}       # новых ответов нет, писать нечего
        assert pairs.remember(conn, changed, ["a", "b"], {"b": 1.0}) == {"a": 2.0}
        assert pairs.remember(conn, changed, ["a", "b"], {"a": 0.5, "b": 1.0}) == {}
        assert pairs.remember(conn, COMPANY, ["a", "b"], {}) == {"a": 0.5, "b": 1.0}
        pairs.forget(conn, COMPANY.id)
        assert pairs.remember(conn, COMPANY, ["a", "b"], {}) == {}


def test_feed_stays_while_a_changed_profile_is_checked(client, model, monkeypatch):  # noqa: F811
    """Раньше после любой правки профиля лента пустела, пока модель не прочтет все новости заново."""
    model(Reading)
    before = [news["id"] for news in wait(client).json()["news"]]
    changed = COMPANY.model_copy(update={"description": "Другое описание"})
    monkeypatch.setattr(store, "load_profiles", lambda folder=None: {} if folder else {"fert": changed})
    body = client.get("/api/feed/fert").json()
    assert [news["id"] for news in body["news"]] == before and all(news["settled"] for news in body["news"])
    assert body["checked"]["done"] == 0 and body["checked"]["earlier"] == 2 and body["checked"]["running"]
    assert "earlier" not in wait(client).json()["checked"]
