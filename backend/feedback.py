"""Отметки пользователя «полезно» и «не по делу» для новости в ленте компании.

Отметка хранится вместе с моментом и периодом ленты, в которой ее поставили: при обучении признаки новости
считаются по тому же окну новостей, что видел пользователь (BM25 и его нормировка зависят от всего окна).
Файл отдельный от базы новостей: базу перезаписывают сборщик и слияние с облачной копией.

Отметки – данные сервиса, в эксперименте они не участвуют. `python -m backend.service.training` обучает на
разметке dev и отметках отдельную модель `results/m5-service.pkl`, ее берет только лента сервиса.
"""
import sqlite3
from datetime import datetime, timezone

from backend.config import get_settings

VOTES = {1: "полезно", -1: "не по делу"}
SCHEMA = """CREATE TABLE IF NOT EXISTS feedback (company_id TEXT, news_id TEXT, vote INTEGER, at TEXT, hours INTEGER,
            created_at TEXT, PRIMARY KEY (company_id, news_id))"""


def connect(path=None) -> sqlite3.Connection:
    conn = sqlite3.connect(path or get_settings().news_db_path.with_name("feedback.db"), timeout=60)
    conn.row_factory = sqlite3.Row
    conn.execute(SCHEMA)
    return conn


def save(conn, company_id: str, news_id: str, vote: int, at: datetime, hours: int) -> None:
    """Новая отметка заменяет прежнюю, 0 снимает отметку."""
    with conn:
        if vote == 0:
            conn.execute("DELETE FROM feedback WHERE company_id = ? AND news_id = ?", (company_id, news_id))
        else:
            conn.execute("INSERT OR REPLACE INTO feedback VALUES (?, ?, ?, ?, ?, ?)",
                         (company_id, news_id, vote, at.isoformat(), hours,
                          datetime.now(timezone.utc).isoformat(timespec="seconds")))


def votes(conn, company_id: str) -> dict[str, int]:
    rows = conn.execute("SELECT news_id, vote FROM feedback WHERE company_id = ?", (company_id,))
    return {row["news_id"]: row["vote"] for row in rows}


def all_votes(conn) -> list[sqlite3.Row]:
    return conn.execute("SELECT * FROM feedback ORDER BY created_at").fetchall()
