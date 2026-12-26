import json
from datetime import datetime, timedelta, timezone

from backend.news import collect, fulltext
from backend.news.sources import SOURCES
from backend.news.store import connect
from tests.test_news_store import feed, raw

NOW = datetime(2026, 11, 12, 12, 0, tzinfo=timezone.utc)


def runs(conn):
    return [tuple(row) for row in conn.execute("SELECT fetched, sources_ok, errors FROM collect_runs ORDER BY id")]


def test_next_collection_is_counted_from_the_last_one(tmp_path):
    conn = connect(tmp_path / "news.db")
    assert collect.seconds_until_due(conn, 30, NOW) == 0
    for finished, wait in ((NOW - timedelta(minutes=10), 20 * 60), (NOW - timedelta(minutes=45), 0)):
        conn.execute("INSERT INTO collect_runs (started_at, finished_at, fetched, new_items, sources_ok, "
                     "sources_failed, errors) VALUES ('', ?, 0, 0, 1, 0, '{}')", (finished.isoformat(),))
        assert collect.seconds_until_due(conn, 30, NOW) == wait


def test_failed_collection_is_logged_and_loop_goes_on(tmp_path):
    conn, lines = connect(tmp_path / "news.db"), []

    def once(conn):
        if not runs(conn):
            raise RuntimeError("нет сети")
        return collect.collect_feeds(conn, fetch=feed(raw("a", "tass", "Цены на сталь выросли")))

    collect.collect_forever(conn, minutes=0, collect=once, log=lines.append, runs=2)
    assert "сбор не удался" in lines[0] and "нет сети" in lines[0] and "'new_items': 1" in lines[1]
    assert runs(conn) == [(0, 0, '{"run": "failed"}'), (1, 1, "{}")]


def test_feed_that_refused_misses_one_collection(tmp_path):
    conn, asked = connect(tmp_path / "news.db"), []

    def fetch(sources):
        asked.append(len(sources))
        failed = [{"source": s["id"], "ok": False, "items": 0, "error": "HTTP 429"} for s in sources
                  if s["id"] == "izvestia"]
        return [], failed

    now = datetime.now(timezone.utc)
    for minutes in (0, 10, 20):                      # пропуск не считается новым отказом и не продлевает отдых
        collect.collect_feeds(conn, fetch, now + timedelta(minutes=minutes))
    assert asked == [len(SOURCES), len(SOURCES) - 1, len(SOURCES)]
    assert [errors for *_, errors in runs(conn)][:2] == ['{"izvestia": "HTTP 429"}',
                                                         '{"izvestia": "пропуск после HTTP 429"}']


def test_period_that_the_feed_no_longer_keeps_is_logged(tmp_path):
    """Лента хранит две записи. Пока одна из них известна или новых меньше, ничего не потеряно."""
    conn, day = connect(tmp_path / "news.db"), datetime.now(timezone.utc).replace(microsecond=0) - timedelta(days=1)
    at = [(day + timedelta(hours=hour)).isoformat() for hour in range(6)]
    for first, second in ((0, 1), (1, 2), (4, 5)):
        news = [raw(f"n{n}", "tass", f"Новость номер {n}") | {"published_at": at[n]} for n in (first, second)]
        collect.collect_feeds(conn, fetch=feed(*news))
    gaps = [json.loads(row[0]) for row in conn.execute("SELECT gaps FROM collect_runs ORDER BY id")]
    assert gaps == [{}, {}, {"tass": [at[2], at[4]]}]


def test_collection_adds_pages_and_skips_translation_without_model(tmp_path, monkeypatch):
    monkeypatch.setenv("LLM_BACKEND", "off")
    collect.translate.get_settings.cache_clear()
    monkeypatch.setattr(collect, "collect_feeds", lambda conn: {"new_items": 1})
    monkeypatch.setattr(fulltext, "fetch_recent", lambda conn: {"with_text": 1})
    try:
        assert collect.collect(connect(tmp_path / "news.db")) == {
            "new_items": 1, "pages": {"with_text": 1}, "translated": "языковая модель выключена"}
    finally:
        collect.translate.get_settings.cache_clear()
