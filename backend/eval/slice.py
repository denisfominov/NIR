"""Замороженный срез новостей для эксперимента и деление на dev и test по времени.

Повтор одной новости из разных лент считается одной новостью: в срез идет главная запись группы, а число
источников сохраняется. Деление только по времени: dev – раньше границы, test – начиная с нее. Так настройка весов
на dev не видит новостей из будущего.

В репозиторий кладется манифест среза: id, источник, ссылка, заголовок, дата. Тексты принадлежат изданиям и в
манифест не попадают, их дает локальная база сборщика. Новости зарубежных лент читаются в переводе на русский,
к остальным добавляется начало статьи со страницы издания.
"""

import json
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path

from backend.news import fulltext, translate

MANIFEST_FIELDS = ("id", "source_id", "url", "title", "published_at", "group_size")
WEEK = timedelta(days=7)


def _published(row) -> str:
    return row["published_at"] or row["fetched_at"]


def load_slice(conn: sqlite3.Connection, start: datetime, end: datetime) -> list[dict]:
    """Главные записи групп с датой в [start, end), по времени."""
    rows = conn.execute(
        """
        SELECT i.*, COALESCE(g.size, 1) AS group_size, g.sources AS group_sources
        FROM news_items i LEFT JOIN news_groups g ON g.id = i.group_id
        WHERE (i.group_id IS NULL OR g.main_item_id = i.id)
          AND COALESCE(i.published_at, i.fetched_at) >= ? AND COALESCE(i.published_at, i.fetched_at) < ?
        """,
        (start.isoformat(), end.isoformat())).fetchall()
    items = []
    for row in rows:
        item = dict(row)
        item["published_at"] = _published(row)
        item["sources"] = json.loads(item.pop("group_sources") or "[]") or [item["source"]]
        items.append(item)
    return sorted(translate.apply(conn, fulltext.apply(conn, items)), key=lambda item: (item["published_at"], item["id"]))


def split_by_time(items: list[dict], boundary: datetime) -> tuple[list[dict], list[dict]]:
    edge = boundary.isoformat()
    dev = [item for item in items if item["published_at"] < edge]
    test = [item for item in items if item["published_at"] >= edge]
    return dev, test


def weeks(start: datetime, end: datetime) -> list[tuple[datetime, datetime]]:
    """Недели части от конца к началу: [конец - 7 дней, конец), затем неделя раньше. Первая может быть короче."""
    found = []
    moment = end
    while moment > start:
        found.append((max(start, moment - WEEK), moment))
        moment -= WEEK
    return found[::-1]


def week_of(published: str, start: datetime, end: datetime) -> tuple[datetime, datetime] | None:
    return next(((a, b) for a, b in weeks(start, end) if a.isoformat() <= published < b.isoformat()), None)


def write_manifest(items: list[dict], path: Path, **meta) -> None:
    """Манифест среза без текстов. `meta` – параметры среза (даты, граница), они пишутся в начало файла."""
    data = {**meta, "count": len(items), "items": [{f: item[f] for f in MANIFEST_FIELDS} for item in items]}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1, default=str) + "\n", encoding="utf-8")


def read_manifest(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def restore(conn: sqlite3.Connection, manifest: dict) -> tuple[list[dict], list[str]]:
    """Новости манифеста с текстами из локальной базы и список id, которых в базе нет."""
    wanted = [entry["id"] for entry in manifest["items"]]
    found = {}
    for start in range(0, len(wanted), 500):
        chunk = wanted[start:start + 500]
        rows = conn.execute(f"SELECT * FROM news_items WHERE id IN ({', '.join('?' * len(chunk))})", chunk)
        found.update({row["id"]: dict(row) for row in rows})
    items = []
    for entry in manifest["items"]:
        if entry["id"] in found:
            items.append({**found[entry["id"]], "published_at": entry["published_at"],
                          "group_size": entry["group_size"]})
    missing = [news_id for news_id in wanted if news_id not in found]
    return translate.apply(conn, fulltext.apply(conn, items)), missing
