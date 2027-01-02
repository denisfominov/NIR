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


@pytest.fixture(autouse=True)
def free(monkeypatch):
    """Рядом может работать настоящий сервис, тест его не ждет."""
    monkeypatch.setattr(translate.turn, "busy", lambda: False)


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
    ago = {hours: (now - timedelta(hours=hours)).isoformat(timespec="seconds") for hours in (0, 1, 2, 30, 40)}
    news = [{**raw(f"n{i}", "bbc", f"Copper {i}"), "published_at": ago[i], "fetched_at": ago[0]} for i in (1, 2, 30)]
    save_items(conn, [*news, {**raw("old", "bbc", "Copper"), "published_at": ago[40], "fetched_at": ago[40]}])
    monkeypatch.setattr(translate, "make_clients", lambda: (Model(), None))
    assert translate.translate_recent(conn, limit=2) == {"translated": 2, "failed": 0}
    assert {row["item_id"] for row in conn.execute("SELECT item_id FROM translations")} == {"n1", "n2"}
    # n30 вышла больше суток назад, но пришла только что: CGTN так отдает часть новостей
    assert translate.translate_recent(conn) == {"translated": 1, "failed": 0}

    def off():
        raise LLMUnavailable("модель выключена")
    monkeypatch.setattr(translate, "make_clients", off)
    assert translate.translate_recent(conn) == "модель выключена"


def test_collector_does_not_repeat_a_failed_translation_every_time(tmp_path, monkeypatch):
    conn = connect(tmp_path / "news.db")
    now = datetime.now(timezone.utc)
    save_items(conn, [{**raw("a", "bbc", "broken answer"), "fetched_at": now.isoformat()}])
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


@pytest.mark.parametrize("text, usual", [
    ("Rs 1,650 crore offering", "Rs 16,5 млрд offering"), ("over Rs 1.67 lakh crore", "over Rs 1,67 трлн"),
    ("Rs 500-600 crore", "Rs 5-6 млрд"), ("Rs 93-crore fraud", "Rs 930 млн fraud"),
    ("1.5 lakh vehicles", "150 тыс. vehicles"),
    ("a Rs 7,500 cr outlay", "a Rs 75 млрд outlay"), ("Copper rose 3% to $9,500", "Copper rose 3% to $9,500")])
def test_indian_units_become_usual_before_translation(text, usual):
    """Модель переводила «1,650 crore» как 165 миллиардов вместо 16,5."""
    assert translate.usual_units(text) == usual
    assert f"Заголовок: {usual}\n" in translate.messages(raw("a", "et", text))[1]["content"]


def test_translation_gives_the_model_to_the_user(tmp_path, monkeypatch):
    """Начатый перевод обрывается и потом делается заново, а если модель не освободилась, новость ждет следующего
    сбора."""
    conn = connect(tmp_path / "news.db")
    save_items(conn, [raw("a", "bbc", "Copper prices rise")])
    model, taken = Model(), iter([translate.turn.Taken()])
    answer = model.chat

    def chat(messages):
        if error := next(taken, None):
            raise error
        return answer(messages)
    model.chat = chat
    monkeypatch.setattr(translate.turn, "busy", lambda: True)
    assert translate.translate(conn, model, until=0) == {"translated": 0, "failed": 0}
    monkeypatch.setattr(translate.turn, "busy", lambda: False)
    assert translate.translate(conn, model) == {"translated": 1, "failed": 0} and next(taken, None) is None
