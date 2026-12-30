"""Какие источники замолчали: перерыв в новостях заметно длиннее обычного для этой ленты.

Лента может отвечать без ошибки и при этом не давать ничего: с 24 декабря так молчали ComNews и «Аграрный бизнес». Порог
у каждой ленты свой, ТАСС пишет каждые несколько минут, а Минэнерго раз в несколько дней. Перерывы считаются в рабочих
часах: выходные и праздники молчанием не считаются.
"""

import sqlite3
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from itertools import pairwise

HISTORY = 30               # дней, по которым виден обычный перерыв
LONGER, LEAST = 1.5, 24    # во сколько раз длиннее обычного и сколько часов не меньше: полный рабочий день
ENOUGH = 5                 # новостей, без которых об обычном перерыве судить рано
MOSCOW = timezone(timedelta(hours=3))
HOLIDAYS = {(12, 31), *((1, day) for day in range(1, 9)), (2, 23), (3, 8), (5, 1), (5, 9), (6, 12), (11, 4)}


def working_hours(start: datetime, end: datetime) -> float:
    """Часы между двумя моментами без выходных и праздников."""
    start, end, total = start.astimezone(MOSCOW), end.astimezone(MOSCOW), 0.0
    while start < end:
        midnight = (start + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
        if start.weekday() < 5 and (start.month, start.day) not in HOLIDAYS:
            total += (min(midnight, end) - start).total_seconds() / 3600
        start = midnight
    return total


def usual(times: list[datetime]) -> float:
    """Самый длинный перерыв между соседними новостями, в рабочих часах."""
    return max((working_hours(one, two) for one, two in pairwise(times)), default=0.0)


def silent(conn: sqlite3.Connection, now: datetime) -> dict[str, dict]:
    """{источник: {`hours` – сколько рабочих часов молчит, `usual` – его обычный перерыв}} для замолчавших."""
    found = defaultdict(list)
    for source, at in conn.execute("SELECT source_id, published_at FROM news_items WHERE published_at BETWEEN ? AND ? "
                                   "ORDER BY published_at",
                                   ((now - timedelta(days=HISTORY)).isoformat(), now.isoformat())):
        found[source].append(datetime.fromisoformat(at))
    late = {}
    for source, times in found.items():
        hours, longest = working_hours(times[-1], now), usual(times)
        if len(times) >= ENOUGH and hours > max(LEAST, LONGER * longest):
            late[source] = {"hours": round(hours), "usual": round(longest, 1)}
    return late
