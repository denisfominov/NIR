import json
import sqlite3

import httpx
import pytest

from backend.config import Settings
from backend.llm.client import CachedClient, HttpClient, LLMUnavailable, OffClient, make_client, parse_json

MESSAGES = [{"role": "user", "content": "Привет"}]


def server(answer="{\"links\": []}", status=200):
    seen = []

    def handle(request):
        seen.append(json.loads(request.content))
        if status != 200:
            return httpx.Response(status)
        return httpx.Response(200, json={"choices": [{"message": {"content": answer}}]})

    return httpx.MockTransport(handle), seen


def test_http_client_sends_deterministic_json_request():
    transport, seen = server()
    client = HttpClient("http://llm.local/v1/", "test-model", transport=transport)
    assert client.chat(MESSAGES) == "{\"links\": []}"
    assert seen[0]["model"] == "test-model" and seen[0]["temperature"] == 0 and seen[0]["seed"] == 0
    assert seen[0]["response_format"] == {"type": "json_object"}


def test_http_errors_become_unavailable():
    transport, _ = server(status=500)
    with pytest.raises(LLMUnavailable):
        HttpClient("http://llm.local/v1", "m", transport=transport).chat(MESSAGES)
    with pytest.raises(LLMUnavailable, match="LLM_BACKEND=off"):
        OffClient().chat(MESSAGES)


def test_slow_model_is_explained():
    def slow(request):
        raise httpx.ReadTimeout("timed out", request=request)

    with pytest.raises(LLMUnavailable, match="не ответила за 3 мин"):
        HttpClient("http://llm.local/v1", "m", transport=httpx.MockTransport(slow)).chat(MESSAGES)


def test_cache_answers_repeated_questions_without_the_model(tmp_path):
    transport, seen = server()
    client = CachedClient(HttpClient("http://llm.local/v1", "m", transport=transport), tmp_path / "cache.db")
    client.chat(MESSAGES)
    client.chat(MESSAGES)
    again = CachedClient(HttpClient("http://llm.local/v1", "m", transport=transport), tmp_path / "cache.db")
    again.chat(MESSAGES)
    assert len(seen) == 1
    other = [{"role": "user", "content": "Другой вопрос"}]
    client.chat(other)
    assert len(seen) == 2


def test_same_question_from_two_processes_does_not_lock_the_cache(tmp_path):
    path = tmp_path / "cache.db"

    class Racing:
        """Пока эта модель отвечает, тот же вопрос успевает ответить и записать другой процесс."""
        model = "m"

        def chat(self, messages):
            CachedClient(HttpClient("http://llm.local/v1", "m", transport=server("первый")[0]), path).chat(messages)
            return "второй"

    assert CachedClient(Racing(), path).chat(MESSAGES) == "второй"
    other = sqlite3.connect(path, timeout=0)                 # блокировка снята сразу
    with other:
        other.execute("INSERT INTO answers VALUES ('k', 'm', 'a', 't')")
    assert other.execute("SELECT answer FROM answers WHERE key != 'k'").fetchone() == ("первый",)


def test_make_client_by_settings(tmp_path):
    assert isinstance(make_client(Settings(llm_backend="off")), OffClient)
    cached = make_client(Settings(_env_file=None, llm_backend="openai", llm_model="test-model",
                                  llm_cache_path=tmp_path / "c.db"))
    assert isinstance(cached, CachedClient) and cached.model == "test-model"
    with pytest.raises(ValueError):
        make_client(Settings(llm_backend="magic"))


def test_parse_json_tolerates_code_fences_and_garbage():
    assert parse_json("```json\n{\"a\": 1}\n```") == {"a": 1}
    assert parse_json("не json") == {}
    assert parse_json("[1, 2]") == {}


def test_lost_connection_is_retried(monkeypatch):
    monkeypatch.setattr("backend.llm.client.time.sleep", lambda seconds: None)
    asked = []

    def answer(request):
        asked.append(request)
        if len(asked) < 3:
            raise httpx.ConnectError("сервер перезапускается")
        return httpx.Response(200, json={"choices": [{"message": {"content": "{}"}}]})
    assert HttpClient("http://x/v1", "m", transport=httpx.MockTransport(answer)).chat([]) == "{}" and len(asked) == 3
