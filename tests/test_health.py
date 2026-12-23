from fastapi.testclient import TestClient

import backend.main as main
from backend import feedback
from backend.news.store import connect


def test_health_on_empty_database(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "connect", lambda: connect(tmp_path / "news.db"))
    votes, open_votes = tmp_path / "feedback.db", feedback.connect
    monkeypatch.setattr(feedback, "connect", lambda path=None: open_votes(votes))
    monkeypatch.setattr(main, "_model_available", lambda: False)
    health = TestClient(main.app).get("/api/health").json()
    assert health["status"] == "ok" and health["last_collected"] is None and health["news_last_day"] == 0
    assert health["model"] is False and health["feedback"] == 0
