from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

import backend.main as main
from backend.company.schema import CompanyProfile
from backend.llm.client import OffClient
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
    return TestClient(main.app)


def test_companies_and_page(client):
    assert client.get("/api/companies").json() == [{"id": "fert", "name": "Тестагро",
                                                   "industry": "Химия, фармацевтика и медицина"}]
    assert "Новости для компании" in client.get("/").text


def test_feed_explains_each_news(client):
    feed = client.get("/api/feed/fert").json()
    assert [n["id"] for n in feed] == ["a", "b"]          # погода не связана, старая новость вне окна
    assert feed[0]["why"][0] == {"reason": "названа компания", "quote": "тестагро"}
    assert {"reason": "фосфорные удобрения", "quote": "фосфорные удобрения"} in feed[1]["why"]


def test_feed_errors(client, monkeypatch):
    assert client.get("/api/feed/none").status_code == 404
    assert client.get("/api/feed/fert", params={"method": "magic"}).status_code == 400
    monkeypatch.setattr(main, "make_client", lambda: OffClient())
    assert client.get("/api/feed/fert", params={"method": "links"}).status_code == 503
