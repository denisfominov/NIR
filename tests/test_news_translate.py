import json
from datetime import datetime, timedelta, timezone

import httpx
import pytest

from backend.llm.client import LLMUnavailable
from backend.news import translate
from backend.news.store import connect, save_items
from backend.news.window import load_window


def raw(id, source, title, summary=""):
    t = "2026-12-18T12:00:00+00:00"
    return {"id": id, "source_id": source, "source": source.upper(), "country": "GB", "official": False,
            "url": f"https://example.org/{id}", "title": title, "summary": summary, "body": "", "has_text": False,
            "published_at": t, "fetched_at": t}


class Model:
    model = "fake"

    def __init__(self):
        self.calls = 0

    def chat(self, messages):
        self.calls += 1
        text = messages[1]["content"]
        if "broken" in text:
            return "not json"
        if "chinese" in text:
            return json.dumps({"title": "Цены на медь 价格", "summary": ""}, ensure_ascii=False)
        if "down" in text:
            raise LLMUnavailable("500")
        return json.dumps({"title": "Цены на медь выросли", "summary": "Медь подорожала на 3%."})


def test_translates_only_english_feeds_once(tmp_path):
    conn = connect(tmp_path / "news.db")
    save_items(conn, [raw("a", "bbc", "Copper prices rise", "Copper rose 3%."), raw("b", "tass", "Медь дорожает"),
                      raw("c", "cnbc", "broken answer")])
    model = Model()
    assert translate.translate(conn, model, log=lambda _: None) == {"translated": 1, "failed": 1}
    assert model.calls == 2
    translate.translate(conn, model, log=lambda _: None)
    assert model.calls == 3  # переведенная новость второй раз не отправляется, сломанная пробуется снова


def test_slice_reads_translation_and_keeps_original(tmp_path):
    conn = connect(tmp_path / "news.db")
    save_items(conn, [raw("a", "bbc", "Copper prices rise", "Copper rose 3%."), raw("b", "tass", "Медь дорожает")])
    translate.translate(conn, Model(), log=lambda _: None)
    conn.commit()
    items = {item["id"]: item for item in load_window(conn, datetime(2026, 12, 18, tzinfo=timezone.utc),
                                                       datetime(2026, 12, 19, tzinfo=timezone.utc))}
    assert items["a"]["title"] == "Цены на медь выросли" and items["a"]["title_original"] == "Copper prices rise"
    assert items["b"]["title"] == "Медь дорожает" and "title_original" not in items["b"]


def test_bad_answers_go_to_the_fallback_and_a_dead_server_stops_the_run(tmp_path):
    conn = connect(tmp_path / "news.db")
    save_items(conn, [raw("a", "bbc", "chinese answer"), raw("b", "bbc", "down 1"), raw("c", "bbc", "fine")])
    assert translate.translate(conn, Model(), log=lambda _: None) == {"translated": 1, "failed": 2}

    class Fallback(Model):
        model = "small"

        def chat(self, messages):
            return json.dumps({"title": "Запасной перевод", "summary": ""}, ensure_ascii=False)

    assert translate.translate(conn, Model(), fallback=Fallback(), log=lambda _: None) == {"translated": 2,
                                                                                          "failed": 0}
    models = {row["item_id"]: row["model"] for row in conn.execute("SELECT * FROM translations")}
    assert models == {"a": "small", "b": "small", "c": "fake"}

    save_items(conn, [raw(f"d{i}", "cnbc", f"down {i}") for i in range(9)])
    with pytest.raises(LLMUnavailable):
        translate.translate(conn, Model(), log=lambda _: None)


def test_collector_translates_fresh_news_and_survives_without_model(tmp_path, monkeypatch):
    conn = connect(tmp_path / "news.db")
    now = datetime.now(timezone.utc)
    news = [{**raw(f"n{i}", "bbc", f"Copper {i}"), "published_at": (now - timedelta(hours=i)).isoformat()}
            for i in (1, 2, 3, 30)]
    save_items(conn, news)
    monkeypatch.setattr(translate, "make_clients", lambda: (Model(), None))
    assert translate.translate_recent(conn, limit=2) == {"translated": 2, "failed": 0}
    assert {row["item_id"] for row in conn.execute("SELECT item_id FROM translations")} == {"n1", "n2"}

    def off():
        raise LLMUnavailable("модель выключена")
    monkeypatch.setattr(translate, "make_clients", off)
    assert translate.translate_recent(conn) == "модель выключена"


def test_collector_does_not_repeat_a_failed_translation_every_time(tmp_path, monkeypatch):
    conn = connect(tmp_path / "news.db")
    now = datetime.now(timezone.utc)
    save_items(conn, [{**raw("a", "bbc", "broken answer"), "published_at": now.isoformat()}])
    model = Model()
    monkeypatch.setattr(translate, "make_clients", lambda: (model, None))
    assert translate.translate_recent(conn) == {"translated": 0, "failed": 1}
    assert translate.translate_recent(conn) == {"translated": 0, "failed": 0} and model.calls == 1
    assert translate.apply(conn, [raw("a", "bbc", "broken answer")])[0]["title"] == "broken answer"
    conn.execute("UPDATE translations SET created_at = ?", ((now - timedelta(hours=7)).isoformat(),))
    assert translate.translate_recent(conn) == {"translated": 0, "failed": 1} and model.calls == 2


def test_no_connection_stops_the_run_and_is_not_a_failed_translation(tmp_path):
    conn = connect(tmp_path / "news.db")
    save_items(conn, [raw("a", "bbc", "Copper prices rise")])

    class NoServer(Model):
        def chat(self, messages):
            raise LLMUnavailable("нет соединения") from httpx.ConnectError("refused")

    with pytest.raises(LLMUnavailable):
        translate.translate(conn, NoServer(), log=lambda _: None)
    assert conn.execute("SELECT COUNT(*) FROM translations").fetchone()[0] == 0


def test_second_process_may_translate_the_same_news(tmp_path):
    """Сборщик и ручной перевод работают одновременно: пока модель отвечала одному, новость перевел другой."""
    path = tmp_path / "news.db"
    conn = connect(path)
    save_items(conn, [raw("a", "bbc", "Copper prices rise")])
    conn.commit()

    class Slow(Model):
        def chat(self, messages):
            other = connect(path)
            translate.translate(other, Model(), log=lambda _: None)
            other.close()
            return super().chat(messages)

    assert translate.translate(conn, Slow(), log=lambda _: None) == {"translated": 1, "failed": 0}
    assert conn.execute("SELECT COUNT(*) FROM translations").fetchone()[0] == 1
