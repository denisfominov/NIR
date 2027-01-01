"""Новости за период: повторы сведены в одну новость, зарубежные – в переводе, к остальным добавлено начало статьи.

Одну и ту же выборку берут лента сервиса и срезы эксперимента.
"""

import sqlite3
from datetime import datetime

from backend.news import fulltext, translate


def load_window(conn: sqlite3.Connection, start: datetime, end: datetime) -> list[dict]:
    """Новости с первой публикацией в [start, end), по времени. Новость – группа повторов: текст и ссылка берутся из
    главной записи, время – по первой записи группы, а число лент считается только по записям до `end`. Если главная
    запись вышла после `end`, вместо нее берется самая ранняя: лента на момент `end` не должна знать ни о поздних
    повторах, ни об их тексте."""
    # главная запись не раньше первой записи группы, поэтому все, что вышло до start, отсекается индексом по времени
    rows = conn.execute(
        """
        SELECT * FROM (
            SELECT i.*, COALESCE(g.first_seen, i.published_at, i.fetched_at) AS first_seen
            FROM news_items i LEFT JOIN news_groups g ON g.id = i.group_id
            WHERE COALESCE(i.published_at, i.fetched_at) >= ? AND (i.group_id IS NULL OR g.main_item_id = i.id))
        WHERE first_seen >= ? AND first_seen < ?
        """,
        (start.isoformat(), start.isoformat(), end.isoformat())).fetchall()
    members = {}
    groups = [row["group_id"] for row in rows if row["group_id"]]
    for chunk in range(0, len(groups), 500):
        part = groups[chunk:chunk + 500]
        for group_id, source in conn.execute(
                f"SELECT group_id, source FROM news_items WHERE group_id IN ({', '.join('?' * len(part))}) "
                "AND COALESCE(published_at, fetched_at) < ?", (*part, end.isoformat())):
            members.setdefault(group_id, []).append(source)
    items = []
    for row in rows:
        item = dict(row)
        if (row["published_at"] or row["fetched_at"]) >= end.isoformat():
            item |= conn.execute("SELECT * FROM news_items WHERE group_id = ? ORDER BY COALESCE(published_at, "
                                 "fetched_at), id LIMIT 1", (row["group_id"],)).fetchone()
        item["published_at"] = item.pop("first_seen")
        sources = members.get(item["group_id"]) or [item["source"]]
        item["group_size"], item["sources"] = len(sources), sorted(set(sources))
        items.append(item)
    items = translate.apply(conn, fulltext.apply(conn, items))
    return sorted(items, key=lambda item: (item["published_at"], item["id"]))
