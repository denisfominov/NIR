"""База новостей в SQLite: записи лент, группы повторов, переводы, тексты статей и журнал сборов.

Повторы склеиваются заново по новостям последних `REGROUP_DAYS` дней: запись из другой ленты может прийти позже.
"""

import json
import sqlite3
from datetime import datetime, timedelta, timezone

from backend import db
from backend.config import get_settings
from backend.news.dedup import group_duplicates

REGROUP_DAYS = 7

# новая миграция дописывается в конец списка, см. backend/db.py
MIGRATIONS = ["""
CREATE TABLE IF NOT EXISTS news_items (
    id TEXT PRIMARY KEY,
    source_id TEXT NOT NULL,
    source TEXT NOT NULL,
    country TEXT,
    official INTEGER NOT NULL DEFAULT 0,
    url TEXT,
    title TEXT NOT NULL,
    summary TEXT NOT NULL DEFAULT '',
    body TEXT NOT NULL DEFAULT '',
    has_text INTEGER NOT NULL DEFAULT 0,
    published_at TEXT,
    fetched_at TEXT NOT NULL,
    saved_at TEXT NOT NULL,
    group_id TEXT
);
CREATE INDEX IF NOT EXISTS news_items_time ON news_items (COALESCE(published_at, fetched_at));
CREATE INDEX IF NOT EXISTS news_items_group ON news_items (group_id);
CREATE TABLE IF NOT EXISTS news_groups (
    id TEXT PRIMARY KEY,
    main_item_id TEXT NOT NULL,
    size INTEGER NOT NULL,
    sources TEXT NOT NULL,
    first_seen TEXT
);
CREATE TABLE IF NOT EXISTS translations (
    item_id TEXT PRIMARY KEY,
    model TEXT NOT NULL,
    title TEXT NOT NULL,
    summary TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS bodies (
    item_id TEXT PRIMARY KEY,
    status INTEGER NOT NULL,
    text TEXT NOT NULL,
    fetched_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS collect_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at TEXT NOT NULL,
    finished_at TEXT NOT NULL,
    fetched INTEGER NOT NULL,
    new_items INTEGER NOT NULL,
    sources_ok INTEGER NOT NULL,
    sources_failed INTEGER NOT NULL,
    errors TEXT NOT NULL
);
""",
              # промежутки, новости которых могли пропасть, см. collect.missed
              "ALTER TABLE collect_runs ADD COLUMN gaps TEXT NOT NULL DEFAULT '{}'"]

ITEM_FIELDS = ["id", "source_id", "source", "country", "official", "url", "title", "summary", "body", "has_text",
               "published_at", "fetched_at"]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def connect(path=None):
    conn = db.connect(path or get_settings().news_db_path, MIGRATIONS)
    conn.row_factory = sqlite3.Row
    return conn


def save_items(conn, items):
    saved_at = utc_now()
    before = conn.total_changes
    conn.executemany(
        f"INSERT OR IGNORE INTO news_items ({', '.join(ITEM_FIELDS)}, saved_at) "
        f"VALUES ({', '.join('?' * len(ITEM_FIELDS))}, ?)",
        [[int(i[f]) if f in ("official", "has_text") else i[f] for f in ITEM_FIELDS] + [saved_at] for i in items],
    )
    return conn.total_changes - before


def members(conn, news_id):
    """Все записи той же новости: сама запись и повторы из других лент. Пустой список, если такой записи нет."""
    rows = conn.execute("SELECT id FROM news_items WHERE id = ? OR group_id = (SELECT group_id FROM news_items "
                        "WHERE id = ?)", (news_id, news_id))
    return [row["id"] for row in rows]


def recent_items(conn, days=REGROUP_DAYS):
    """Новости за последние `days` дней и все записи их групп, даже более ранние. Если пересчитать группу только по
    свежим записям, старые записи останутся со ссылкой на удаленную группу и выпадут из среза."""
    since = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat(timespec="seconds")
    rows = conn.execute(
        """SELECT * FROM news_items WHERE COALESCE(published_at, fetched_at) >= ? OR group_id IS NULL
           OR group_id IN (SELECT group_id FROM news_items WHERE COALESCE(published_at, fetched_at) >= ?)
           ORDER BY id""",
        (since, since)).fetchall()
    return [{**dict(r), "official": bool(r["official"]), "has_text": bool(r["has_text"])} for r in rows]


def regroup(conn, days=REGROUP_DAYS):
    items = recent_items(conn, days)
    if not items:
        return 0
    groups = group_duplicates(items)
    old_groups = {i["group_id"] for i in items if i["group_id"]}
    conn.executemany("DELETE FROM news_groups WHERE id = ?", [(g,) for g in old_groups])
    conn.executemany(
        "INSERT OR REPLACE INTO news_groups (id, main_item_id, size, sources, first_seen) VALUES (?, ?, ?, ?, ?)",
        [(g["id"], g["main"]["id"], len(g["items"]), json.dumps(g["sources"], ensure_ascii=False), g["first_seen"])
         for g in groups])
    conn.executemany("UPDATE news_items SET group_id = ? WHERE id = ?",
                     [(g["id"], item_id) for g in groups for item_id in g["items"]])
    return len(groups)
