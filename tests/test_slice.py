from datetime import datetime, timezone

import pytest

from backend.eval.slice import load_slice, read_manifest, restore, split_by_time, week_of, weeks, write_manifest
from backend.news.store import connect, regroup, save_items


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
    items = load_slice(conn, at(14, 0), at(21, 0))
    assert [item["id"] for item in items] == ["b", "c", "d"]
    assert items[0]["group_size"] == 2
    assert items[0]["sources"] == ["RBC", "TASS"]
    assert items[1]["sources"] == ["TASS"]


def test_slice_does_not_see_repeats_after_its_end(conn):
    # ТАСС дал новость в 12:00, РБК с полным текстом – в 13:00; срез до 12:30 видит одну ленту, а время новости –
    # время первой публикации, хотя текст берется у РБК
    before = load_slice(conn, at(14, 0), datetime(2026, 12, 14, 12, 30, tzinfo=timezone.utc))
    assert [(i["id"], i["group_size"], i["sources"], i["published_at"]) for i in before] == [
        ("b", 1, ["TASS"], at(14).isoformat())]
    after = load_slice(conn, datetime(2026, 12, 14, 12, 30, tzinfo=timezone.utc), at(21, 0))
    assert "b" not in [i["id"] for i in after]                     # новость не переезжает в следующую часть


def test_split_by_time_keeps_order_and_boundary(conn):
    items = load_slice(conn, at(14, 0), at(21, 0))
    dev, test = split_by_time(items, at(16, 12))
    assert [i["id"] for i in dev] == ["b"]
    assert [i["id"] for i in test] == ["c", "d"]


def test_manifest_has_no_texts_and_restores_from_db(conn, tmp_path):
    items = load_slice(conn, at(14, 0), at(21, 0))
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
    from backend.eval.slice import changed, text_hash
    item = {"id": "a", "title": "Сталь подорожала", "summary": "", "body": ""}
    manifest = {"items": [{"id": "a", "text": text_hash(item)}]}
    assert changed([item], manifest) == []
    assert changed([{**item, "body": "Скачан текст статьи"}], manifest) == ["a"]
    assert changed([item], {"items": [{"id": "a"}]}) == []        # старый манифест без отпечатка


def test_collection_gaps_count_only_successful_runs(tmp_path):
    from datetime import datetime, timezone
    from backend.eval.slice import collection_gaps, hours_lost
    from backend.news.store import connect
    conn = connect(tmp_path / "news.db")
    at = lambda h, m=0: datetime(2026, 12, 18, h, m, tzinfo=timezone.utc)  # noqa: E731
    # в 3:00 сети не было, в 6:00 не ответил ТАСС
    for started, ok, errors in ((at(0, 10), 24, "{}"), (at(0, 20), 24, "{}"), (at(3), 0, "{}"),
                                (at(6), 23, '{"tass": "HTTP 403"}')):
        conn.execute("INSERT INTO collect_runs (started_at, finished_at, fetched, new_items, sources_ok, "
                     "sources_failed, errors) VALUES (?, ?, 0, 0, ?, 0, ?)", (started.isoformat(), "", ok, errors))
    assert collection_gaps(conn, at(0), at(7)) == [("2026-12-18T00:20+00:00", "2026-12-18T06:00+00:00"),
                                                   ("2026-12-18T06:00+00:00", "2026-12-18T07:00+00:00")]
    assert hours_lost(conn, at(0), at(6, 20), ["tass", "rbc"]) == {"tass": 6.0, "rbc": 5.7}


def test_runs_every_half_hour_are_not_gaps(tmp_path):
    from datetime import datetime, timezone
    from backend.eval.slice import collection_gaps
    from backend.news.store import connect
    conn = connect(tmp_path / "news.db")
    # 15.12 сборщик запускался раз в 30 минут, каждый следующий запуск – на несколько секунд позже
    for started in ("00:09:41", "00:39:44", "01:09:55", "01:40:02"):
        conn.execute("INSERT INTO collect_runs (started_at, finished_at, fetched, new_items, sources_ok, "
                     "sources_failed, errors) VALUES (?, '', 0, 0, 24, 0, '{}')", (f"2026-12-15T{started}+00:00",))
    start, end = (datetime(2026, 12, 15, h, tzinfo=timezone.utc) for h in (0, 2))
    assert collection_gaps(conn, start, end) == []
