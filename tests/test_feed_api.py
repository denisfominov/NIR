import threading
import time
from types import SimpleNamespace
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest
from fastapi.testclient import TestClient

import backend.main as main
from backend import feedback
from backend.company.schema import CompanyProfile
from backend.news.store import connect, regroup, save_items

COMPANY = CompanyProfile.model_validate({
    "id": "fert", "name": "Тестагро", "size": "large", "okved": "20.15", "region": "Москва",
    "products": [{"value": "фосфорные удобрения", "source": "s", "terms": ["фосфорные удобрения"]}],
    "sources": [{"id": "s", "title": "Отчет", "url": "https://example.org", "accessed": "2026-12-14"}],
})


@pytest.fixture
def client(tmp_path, monkeypatch):
    db = tmp_path / "news.db"
    conn = connect(db)
    now = datetime.now(timezone.utc)
    items = [("a", "Тестагро открыла завод", 2), ("b", "Цены на фосфорные удобрения выросли", 5),
             ("c", "Прогноз погоды", 1), ("d", "Тестагро отчиталась", 24 * 10)]
    save_items(conn, [{"id": i, "source_id": "tass", "source": "TASS", "country": "RU", "official": False,
                       "url": f"https://tass.example/{i}", "title": title, "summary": "", "body": "",
                       "has_text": False, "published_at": (now - timedelta(hours=h)).isoformat(),
                       "fetched_at": now.isoformat()} for i, title, h in items])
    regroup(conn)
    conn.commit()
    monkeypatch.setattr(main, "load_profiles", lambda: {"fert": COMPANY})
    monkeypatch.setattr(main, "connect", lambda: connect(db))
    votes_db, open_votes = tmp_path / "feedback.db", feedback.connect
    monkeypatch.setattr(feedback, "connect", lambda path=None: open_votes(votes_db))
    monkeypatch.setattr(main, "_model_available", lambda: False)
    return TestClient(main.app)


def test_companies_and_page(client):
    assert client.get("/api/companies").json() == [{"id": "fert", "name": "Тестагро",
                                                   "industry": "Химия, фармацевтика и медицина"}]
    assert "Новости для компании" in client.get("/").text
    assert client.get("/favicon.ico").headers["content-type"] == "image/png"


def test_feed_explains_each_news(client):
    feed = client.get("/api/feed/fert").json()
    assert [n["id"] for n in feed] == ["a", "b"]          # погода не связана, старая новость вне окна
    assert feed[0]["source"] == "ТАСС"                    # название издания по-русски, в базе – из ленты
    assert [n["level"] for n in feed] == ["company", "business"]
    assert feed[0]["why"][0] == {"reason": "названа компания", "quote": "тестагро", "fact": "name"}
    assert {"reason": "фосфорные удобрения", "quote": "фосфорные удобрения",
            "fact": "term:фосфорные удобрения"} in feed[1]["why"]


def test_feed_errors(client, monkeypatch):
    assert client.get("/api/feed/none").status_code == 404
    assert client.get("/api/feed/fert", params={"method": "magic"}).status_code == 400
    monkeypatch.setattr(main, "get_settings", lambda: SimpleNamespace(llm_backend="off"))
    assert client.get("/api/feed/fert", params={"method": "links"}).status_code == 503


def test_feed_at_past_date_sees_only_older_news(client):
    at = (datetime.now(timezone.utc) - timedelta(hours=3)).isoformat()
    ids = [news["id"] for news in client.get("/api/feed/fert", params={"at": at}).json()]
    assert ids == ["b"]                                    # «a» вышла позже, «d» – раньше окна в трое суток


def test_company_profile(client):
    profile = client.get("/api/company/fert").json()
    # ключи фактов те же, что в причинах ленты: по ним страница считает новости у каждого факта
    assert profile["products"] == [{"text": "фосфорные удобрения", "key": "term:фосфорные удобрения"}]
    assert profile["geo"] == [{"text": "Москва", "key": "geo:москва"}]



def test_model_facts_have_profile_keys(client):
    profile = client.get("/api/company/fert").json()
    known = {tag["key"] for group in ("products", "inputs", "markets", "customers", "suppliers", "topics", "geo")
             for tag in profile[group]}
    assert set(main._link_keys(COMPANY).values()) == known | {"name", "industry"}


class Answer:
    model = "fake"

    def __init__(self, text):
        self.text = text

    def chat(self, messages):
        assert "Тестагро открыла завод" in messages[1]["content"]
        return self.text


def test_impact_needs_quote_from_news(client, monkeypatch):
    good = '{"kind": "opportunity", "effect": "Больше выпуск.", "quote": "открыла завод", "action": "Оценить объем."}'
    monkeypatch.setattr(main, "make_client", lambda: Answer(good))
    assert client.get("/api/impact/fert/a").json()["kind"] == "opportunity"
    made_up = good.replace("открыла завод", "закрыла завод")
    monkeypatch.setattr(main, "make_client", lambda: Answer(made_up))
    assert "цитатой" in client.get("/api/impact/fert/a").json()["error"]
    assert client.get("/api/impact/fert/none").status_code == 404


def test_feedback_shows_in_feed(client):
    assert client.post("/api/feedback", json={"company_id": "fert", "news_id": "b", "vote": -1}).json() == {"ok": True}
    assert [n["vote"] for n in client.get("/api/feed/fert").json()] == [0, -1]
    client.post("/api/feedback", json={"company_id": "fert", "news_id": "b", "vote": 0})       # снять отметку
    assert [n["vote"] for n in client.get("/api/feed/fert").json()] == [0, 0]
    assert client.post("/api/feedback", json={"company_id": "fert", "news_id": "b", "vote": 5}).status_code == 422


def test_digest_is_word_file(client):
    body = {"company": "Тестагро", "period": "Лента за 3 дня", "entries": [
        {"title": "Тестагро открыла завод", "url": "https://tass.example/a", "source": "ТАСС",
         "published_at": "2026-12-17T10:00:00+00:00", "level": "company",
         "impact": {"kind": "opportunity", "effect": "Больше выпуск.", "action": ""}}]}
    response = client.post("/api/digest.docx", json=body)
    assert response.status_code == 200 and response.content[:2] == b"PK"   # docx – это zip-архив


def test_input_limits_and_unsafe_links(client):
    assert client.get("/api/feed/fert", params={"hours": 100000}).status_code == 422
    entry = {"title": "x", "url": "javascript:alert(1)", "source": "", "published_at": "2026-12-17T10:00:00+00:00",
             "level": "company"}
    bad = {"company": "Тестагро", "period": "", "entries": [entry]}
    assert client.post("/api/digest.docx", json=bad).status_code == 422
    assert main.safe_url("javascript:alert(1)") == "" and main.safe_url("https://tass.ru/a") == "https://tass.ru/a"


class Links:
    """Модель для M4: связывает с компанией каждую новость, где она названа. Как и кэш ответов (соединение SQLite),
    работает только в том потоке, где создана."""
    model = "fake"

    def __init__(self):
        self.thread = threading.get_ident()

    def chat(self, messages):
        if threading.get_ident() != self.thread:
            raise RuntimeError("клиент создан в другом потоке")
        found = "Тестагро" in messages[1]["content"].split("Новость:")[1]
        return '{"links": [{"fact": "n1", "quote": "Тестагро", "why": "названа"}]}' if found else '{"links": []}'


def wait_links(client):
    for _ in range(100):                                  # первый ответ – 202 с прогрессом, потом готовая лента
        response = client.get("/api/feed/fert", params={"method": "links"})
        if response.status_code != 202:
            return response
        assert response.json()["pending"] and response.json()["total"] == 2   # кандидаты – a и b
        time.sleep(0.05)
    raise AssertionError("лента M4 не построилась")


def test_links_feed_is_computed_in_background(client, monkeypatch):
    monkeypatch.setattr(main, "get_settings", lambda: SimpleNamespace(llm_backend="openai"))
    monkeypatch.setattr(main, "make_client", Links)
    main.JOBS.clear()
    response = wait_links(client)
    assert [n["id"] for n in response.json()] == ["a"]
    assert response.json()[0]["why"][0]["reason"] == "названа компания"
    assert response.json()[0]["why"][0]["fact"] == "name"                      # номер факта M4 – ключ профиля


class Broken:
    model = "fake"

    def chat(self, messages):
        raise RuntimeError("сбой")


def test_links_feed_reports_error_from_thread(client, monkeypatch):
    monkeypatch.setattr(main, "get_settings", lambda: SimpleNamespace(llm_backend="openai"))
    monkeypatch.setattr(main, "make_client", Broken)
    main.JOBS.clear()
    response = wait_links(client)
    assert response.status_code == 503 and "сбой" in response.json()["detail"]


class Model:
    """M5: важнее та новость, где названа компания (первый признак – name)."""

    def predict_proba(self, X):
        return np.column_stack([1 - X[:, 0], X[:, 0]])


def test_learned_feed(client, monkeypatch):
    monkeypatch.setattr(main, "_m5_model", lambda: Model())
    monkeypatch.setattr(main.dense, "make_embedder", lambda: None)
    feed = client.get("/api/feed/fert", params={"method": "learned", "k": 2}).json()
    assert feed[0]["id"] == "a" and feed[0]["level"] == "company"
    monkeypatch.setattr(main, "_m5_model", lambda: None)
    assert client.get("/api/feed/fert", params={"method": "learned"}).status_code == 503


def test_health_reports_collection_and_feedback(client):
    health = client.get("/api/health").json()
    assert health["status"] == "ok" and health["news_last_day"] == 3 and health["feedback"] == 0


def test_digest_keeps_entry_without_link(client):
    entry = {"title": "Без ссылки", "url": "", "source": "ТАСС", "published_at": "2026-12-17T10:00:00+00:00",
             "level": "company"}
    response = client.post("/api/digest.docx", json={"company": "Тестагро", "period": "", "entries": [entry]})
    assert response.status_code == 200


def test_train_on_votes_in_background(client, monkeypatch, tmp_path):
    service = tmp_path / "m5-service.pkl"
    service.write_bytes(b"old")
    monkeypatch.setattr(main, "RESULTS", tmp_path)
    assert client.post("/api/train").status_code == 400 and not service.exists()   # отметок нет: модель сервиса снята
    client.post("/api/feedback", json={"company_id": "fert", "news_id": "a", "vote": 1})
    trained = SimpleNamespace(chosen="логистическая регрессия", pairs=10, cv={"логистическая регрессия": 0.5})
    monkeypatch.setattr(main.run, "train_service", lambda embedder=None: trained)
    monkeypatch.setattr(main.dense, "make_embedder", lambda: None)
    main.TRAINING.update(state="idle")
    assert client.post("/api/train").status_code == 202
    for _ in range(100):
        job = client.get("/api/train").json()
        if job["state"] != "running":
            break
        time.sleep(0.02)
    assert job["state"] == "done" and job["votes"] == 1 and job["useful"] == 1 and job["precision"] == 0.5


def test_reason_text_on_page():
    from backend.match.score import Evidence
    region, country = Evidence("geo", "region:Мурманская область", ["мурманск"], False), \
        Evidence("geo", "country:южная корея", ["корея"], False)
    assert main._reason(region) == "география: Мурманская область"
    assert main._reason(country) == "география: Южная Корея"
    assert main._e("Ключевая ставка и стоимость заёмных денег") == "Ключевая ставка и стоимость заемных денег"
