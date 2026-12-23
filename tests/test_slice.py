from datetime import datetime, timezone

import pytest

from backend.eval.slice import (
    changed,
    collection_gaps,
    hours_lost,
    read_manifest,
    restore,
    text_hash,
    week_of,
    weeks,
    write_manifest,
)
from backend.news.store import connect, regroup, save_items
from backend.news.window import load_window


def at(day, hour=12):
    return datetime(2026, 12, day, hour, tzinfo=timezone.utc)


def raw(id, source, title, day, hour=12, body=""):
    t = at(day, hour).isoformat()
    return {"id": id, "source_id": source, "source": source.upper(), "country": "RU", "official": False,
            "url": f"https://{source}.example/{id}", "title": title, "summary": "", "body": body,
            "has_text": bool(body), "published_at": t, "fetched_at": t}


@pytest.fixture
def conn(tmp_path):
    conn = connect(tmp_path / "news.db")
    save_items(conn, [
        raw("a", "tass", "Central bank kept the key rate at 16 percent", 14),
        raw("b", "rbc", "Central bank kept the key rate at 16 percent", 14, 13, body="Full text"),
        raw("c", "tass", "Steel prices fell in China", 16),
        raw("d", "cbr", "Inflation slowed in November", 20),
        raw("e", "tass", "Outside of the slice", 25),
    ])
    regroup(conn)
    return conn


def test_slice_takes_one_item_per_duplicate_group_and_window(conn):
    items = load_window(conn, at(14, 0), at(21, 0))
    assert [item["id"] for item in items] == ["b", "c", "d"]
    assert items[0]["group_size"] == 2
    assert items[0]["sources"] == ["RBC", "TASS"]
    assert items[1]["sources"] == ["TASS"]


def test_slice_does_not_see_repeats_after_its_end(conn):
    # ТАСС дал новость в 12:00, РБК с полным текстом – в 13:00; срез до 12:30 видит одну ленту, а время новости –
    # время первой публикации, хотя текст берется у РБК
    before = load_window(conn, at(14, 0), datetime(2026, 12, 14, 12, 30, tzinfo=timezone.utc))
    assert [(i["id"], i["group_size"], i["sources"], i["published_at"]) for i in before] == [
        ("b", 1, ["TASS"], at(14).isoformat())]
    after = load_window(conn, datetime(2026, 12, 14, 12, 30, tzinfo=timezone.utc), at(21, 0))
    assert "b" not in [i["id"] for i in after]                     # новость не переезжает в следующую часть


def test_manifest_has_no_texts_and_restores_from_db(conn, tmp_path):
    items = load_window(conn, at(14, 0), at(21, 0))
    path = tmp_path / "slices" / "dec.json"
    write_manifest(items, path, start=at(14, 0), end=at(21, 0))
    manifest = read_manifest(path)
    assert manifest["count"] == 3 and manifest["start"].startswith("2026-12-14")
    assert "body" not in manifest["items"][0] and "summary" not in manifest["items"][0]

    restored, missing = restore(conn, manifest)
    assert [i["id"] for i in restored] == ["b", "c", "d"] and missing == []
    assert restored[0]["body"] == "Full text" and restored[0]["group_size"] == 2

    manifest["items"].append({"id": "lost", "source_id": "x", "url": "", "title": "", "published_at": "",
                              "group_size": 1})
    assert restore(conn, manifest)[1] == ["lost"]


def test_weeks_go_back_from_the_end():
    assert weeks(at(15, 0), at(29, 0)) == [(at(15, 0), at(22, 0)), (at(22, 0), at(29, 0))]
    assert weeks(at(15, 0), at(19, 0)) == [(at(15, 0), at(19, 0))]
    assert weeks(at(10, 0), at(29, 0))[0] == (at(10, 0), at(15, 0))
    assert week_of(at(22, 0).isoformat(), at(15, 0), at(29, 0)) == (at(22, 0), at(29, 0))
    assert week_of(at(29, 0).isoformat(), at(15, 0), at(29, 0)) is None


def test_manifest_keeps_text_fingerprint_and_detects_changes():
    item = {"id": "a", "title": "Сталь подорожала", "summary": "", "body": ""}
    manifest = {"items": [{"id": "a", "text": text_hash(item)}]}
    assert changed([item], manifest) == []
    assert changed([{**item, "body": "Скачан текст статьи"}], manifest) == ["a"]
    assert changed([item], {"items": [{"id": "a"}]}) == []        # старый манифест без отпечатка


def test_collection_gaps_count_only_successful_runs(tmp_path):
    conn = connect(tmp_path / "news.db")
    # в 3:00 сети не было, в 6:00 не ответил ТАСС
    for started, ok, errors in (("00:10", 24, "{}"), ("00:20", 24, "{}"), ("03:00", 0, "{}"),
                                ("06:00", 23, '{"tass": "HTTP 403"}')):
        conn.execute("INSERT INTO collect_runs (started_at, finished_at, fetched, new_items, sources_ok, "
                     "sources_failed, errors) VALUES (?, '', 0, 0, ?, 0, ?)",
                     (f"2026-12-18T{started}:00+00:00", ok, errors))
    assert collection_gaps(conn, at(18, 0), at(18, 7)) == [("2026-12-18T00:20+00:00", "2026-12-18T06:00+00:00"),
                                                           ("2026-12-18T06:00+00:00", "2026-12-18T07:00+00:00")]
    end = at(18, 6).replace(minute=20)
    assert hours_lost(conn, at(18, 0), end, ["tass", "rbc"]) == {"tass": 6.0, "rbc": 5.7}


def test_runs_every_half_hour_are_not_gaps(tmp_path):
    conn = connect(tmp_path / "news.db")
    # 15.12 сборщик запускался раз в 30 минут, каждый следующий запуск – на несколько секунд позже
    for started in ("00:09:41", "00:39:44", "01:09:55", "01:40:02"):
        conn.execute("INSERT INTO collect_runs (started_at, finished_at, fetched, new_items, sources_ok, "
                     "sources_failed, errors) VALUES (?, '', 0, 0, 24, 0, '{}')", (f"2026-12-15T{started}+00:00",))
    assert collection_gaps(conn, at(15, 0), at(15, 2)) == []
