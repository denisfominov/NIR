import pytest
from fastapi.testclient import TestClient

from backend.company.schema import CompanyProfile
from backend.eval import label_app
from backend.eval.labels import add_to_label_file, read_labels
from backend.eval.slice import write_manifest
from backend.news.store import connect, save_items

COMPANY = CompanyProfile.model_validate({
    "id": "fert", "name": "Тестагро", "size": "large", "okved": "20.15", "region": "Москва",
    "description": "Производитель удобрений",
    "products": [{"value": "фосфорные удобрения", "source": "s"}],
    "sources": [{"id": "s", "title": "Отчет", "url": "https://example.org", "accessed": "2026-12-14"}],
})


@pytest.fixture
def client(tmp_path, monkeypatch):
    db = tmp_path / "news.db"
    conn = connect(db)
    t = "2026-12-15T12:00:00+00:00"
    save_items(conn, [{"id": i, "source_id": "tass", "source": "TASS", "country": "RU", "official": False,
                       "url": f"https://tass.example/{i}", "title": f"Новость {i}", "summary": "Анонс", "body": "",
                       "has_text": False, "published_at": t, "fetched_at": t} for i in ("a", "b")])
    conn.commit()
    add_to_label_file(tmp_path / "labels" / "dev" / "fert.csv", ["a", "b"])
    write_manifest([], tmp_path / "slices" / "dev.json", start="2026-12-15T00:00:00+00:00",
                   end="2026-12-29T00:00:00+00:00")
    monkeypatch.setattr(label_app, "LABELS", tmp_path / "labels")
    monkeypatch.setattr(label_app, "SLICES", tmp_path / "slices")
    monkeypatch.setattr(label_app, "load_profiles", lambda: {"fert": COMPANY})
    monkeypatch.setattr(label_app, "connect", lambda: connect(db))
    return TestClient(label_app.app), tmp_path


def test_page_and_progress(client):
    app, _ = client
    assert "Разметка новостей" in app.get("/").text
    assert app.get("/api/progress").json() == [{"set": "dev", "company": "fert", "total": 2, "done": 0}]


def test_next_pair_shows_company_and_news_then_saves_grade(client):
    app, root = client
    data = app.get("/api/next", params={"set": "dev", "company": "fert"}).json()
    assert data["company"]["products"] == ["фосфорные удобрения"]
    assert data["news"]["id"] == "a" and data["left"] == 2
    assert data["news"]["week"] == "15.12–22.12"

    response = app.post("/api/label", json={"set": "dev", "company": "fert", "news_id": "a", "grade": 2})
    assert response.json() == {"ok": True}
    assert read_labels(root / "labels" / "dev" / "fert.csv") == {"a": 2}
    assert app.get("/api/next", params={"set": "dev", "company": "fert"}).json()["news"]["id"] == "b"


def test_wrong_grade_or_file_is_rejected(client):
    app, _ = client
    wrong = {"set": "dev", "company": "fert", "news_id": "a", "grade": 5}
    assert app.post("/api/label", json=wrong).status_code == 422
    assert app.get("/api/next", params={"set": "dev", "company": "none"}).status_code == 404
    assert app.get("/api/next", params={"set": "..", "company": "fert"}).status_code == 404


def test_all_done(client):
    app, _ = client
    for news_id in ("a", "b"):
        app.post("/api/label", json={"set": "dev", "company": "fert", "news_id": news_id, "grade": 0})
    data = app.get("/api/next", params={"set": "dev", "company": "fert"}).json()
    assert data["news"] is None and data["left"] == 0
