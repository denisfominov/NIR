"""Вливает в локальную базу новости из другой базы, например собранной по расписанию на GitHub Actions.

    gh workflow run collect.yml && gh run download <номер запуска> -n news-db -D cloud
    uv run python -m backend.news.merge cloud/news.db

Ноутбук со сборщиком спит, и ленты с коротким окном (ТАСС, Интерфакс) теряют новости за это время. Облачный сборщик
работает тем же кодом, поэтому id новостей совпадают (хэш ссылки), и объединение – это добавление записей, которых
нет. Переносятся новости, журнал запусков (по нему считаются перерывы в сборе) и скачанные тексты статей. Неудачные
попытки скачать страницу не переносятся: с другого адреса страница может открыться, ее скачает `fulltext`.
После объединения повторы склеиваются заново.
"""

import argparse
import sqlite3
from pathlib import Path

from backend.news.store import ITEM_FIELDS, connect, regroup


def merge(conn: sqlite3.Connection, other: Path) -> dict[str, int]:
    source = sqlite3.connect(other)
    source.row_factory = sqlite3.Row
    fields = [*ITEM_FIELDS, "saved_at"]
    known = {row[0] for row in conn.execute("SELECT id FROM news_items")}
    new = [row for row in source.execute("SELECT * FROM news_items") if row["id"] not in known]
    with conn:
        insert = f"INSERT INTO news_items ({', '.join(fields)}) VALUES ({', '.join('?' * len(fields))})"
        conn.executemany(insert, [tuple(row[f] for f in fields) for row in new])
        columns = "started_at, finished_at, fetched, new_items, sources_ok, sources_failed, errors"
        known = {tuple(row) for row in conn.execute(f"SELECT {columns} FROM collect_runs")}
        runs = [tuple(row) for row in source.execute(f"SELECT {columns} FROM collect_runs") if tuple(row) not in known]
        conn.executemany(f"INSERT INTO collect_runs ({columns}) VALUES (?, ?, ?, ?, ?, ?, ?)", runs)
        before = conn.total_changes
        has_bodies = source.execute("SELECT 1 FROM sqlite_master WHERE name = 'bodies'").fetchone()
        rows = source.execute("SELECT * FROM bodies WHERE text != ''").fetchall() if has_bodies else []
        conn.executemany("INSERT INTO bodies VALUES (?, ?, ?, ?) ON CONFLICT(item_id) DO UPDATE SET "
                         "status = excluded.status, text = excluded.text, fetched_at = excluded.fetched_at "
                         "WHERE bodies.text = ''",
                         [(r["item_id"], r["status"], r["text"], r["fetched_at"]) for r in rows])
        bodies = conn.total_changes - before
    regroup(conn)
    conn.commit()
    # новости из уже нарезанного периода меняют срез и прогретый кэш модели, поэтому самая ранняя видна сразу
    earliest = min((row["published_at"] or row["fetched_at"] for row in new), default="")
    return {"items": len(new), "earliest": earliest, "runs": len(runs), "bodies": bodies}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Вливает новости из другой базы в локальную")
    parser.add_argument("other", type=Path)
    print(merge(connect(), parser.parse_args().other))
