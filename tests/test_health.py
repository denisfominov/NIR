import threading

import pytest
from fastapi.testclient import TestClient

from backend import main
from backend.config import get_settings


@pytest.fixture
def empty(tmp_path, monkeypatch):
    monkeypatch.setenv("NEWS_DB_PATH", str(tmp_path / "news.db"))
    monkeypatch.setenv("LLM_BACKEND", "off")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_health_on_empty_database(empty):
    health = TestClient(main.app).get("/api/health").json()
    assert health["status"] == "ok" and health["last_collected"] is None and health["news_last_day"] == 0
    assert health["model"] is False and health["busy"] is False and health["marks"] == 0


def test_server_builds_one_feed_at_start(empty, monkeypatch):
    built, build = threading.Event(), main.feed.build
    monkeypatch.setattr(main.feed, "build", lambda *args, **kwargs: (build(*args, **kwargs), built.set()))
    with TestClient(main.app):
        assert built.wait(timeout=10)
