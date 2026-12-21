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
