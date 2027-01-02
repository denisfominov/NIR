"""Проверка собранных новостей: сбор прошел без ошибок, а новости издания бесполезны.

    uv run python -m backend.news.quality

DairyNews с 22 декабря выходил на английском и считался русским: 101 новость не переводилась и не находилась ни для
одной компании. У Retail.ru каждая статья начиналась с приглашения подписаться. Ошибок при этом нет, поэтому за
последние `DAYS` дней сравниваются сами записи: на каком языке заголовки, есть ли текст, не начинаются ли статьи
одинаково. Замечания видны и в «Справке».
"""

import re
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from datetime import datetime, timedelta, timezone

from backend.news.fulltext import NO_PAGE
from backend.news.sources import ENGLISH, TITLES
from backend.news.store import connect

DAYS, ENOUGH = 3, 10       # по меньшему числу записей судить рано
MOST = 0.5                 # доля записей издания, при которой это уже правило, а не случай
RUSSIAN = re.compile("[а-яё]", re.I)


def strange(conn: sqlite3.Connection, now: datetime) -> dict[str, list[str]]:
    """{источник: замечания}. Изданий без замечаний в ответе нет."""
    rows = defaultdict(list)
    for source, title, text in conn.execute(
            "SELECT i.source_id, i.title, COALESCE(NULLIF(i.body, ''), b.text) FROM news_items i "
            "LEFT JOIN bodies b ON b.item_id = i.id WHERE i.fetched_at BETWEEN ? AND ?",
            ((now - timedelta(days=DAYS)).isoformat(), now.isoformat())):
        rows[source].append((title, text))
    found = defaultdict(list)
    for source, items in rows.items():
        if len(items) < ENOUGH or source in ENGLISH:
            continue
        texts = [text for _, text in items if text]
        asked = sum(text is not None for _, text in items)               # у остальных страница еще не скачивалась
        if sum(not RUSSIAN.search(title) for title, _ in items) > MOST * len(items):
            found[source].append("заголовки не на русском, перевода нет")
        if source not in NO_PAGE and asked >= ENOUGH and len(texts) < (1 - MOST) * asked:
            found[source].append(f"без текста статьи {asked - len(texts)} из {asked}")
        line, count = Counter(text.split("\n")[0] for text in texts).most_common(1)[0] if texts else ("", 0)
        if count >= ENOUGH and count > MOST * len(texts):
            found[source].append(f"статьи начинаются одинаково: «{line[:60]}»")
    return dict(found)


def main() -> None:
    with closing(connect()) as conn:
        found = strange(conn, datetime.now(timezone.utc))
    print("\n".join(f"{TITLES.get(source, source)}: {'; '.join(notes)}" for source, notes in sorted(found.items()))
          or "замечаний нет")


if __name__ == "__main__":
    main()
