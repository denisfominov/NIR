"""Открытие баз SQLite и их миграции.

Миграции – список SQL-скриптов, номер последнего выполненного хранится в самой базе (`PRAGMA user_version`). Чтобы
изменить схему, в конец списка дописывается новый скрипт: старая база получит только его, новая – все по порядку.
Уже выпущенные скрипты не меняются. Базы, созданные до появления миграций, имеют номер 0, поэтому первый скрипт
написан через `IF NOT EXISTS`.
"""

import sqlite3
from pathlib import Path

LOCK_TIMEOUT = 60  # секунд ждать, пока в базу пишет другой процесс (сборщик, страница ленты, эксперимент)

# кэш ответов модели и векторов: один файл, `llm/client.py` и `match/dense.py`
CACHE = ["""
CREATE TABLE IF NOT EXISTS answers (key TEXT PRIMARY KEY, model TEXT, answer TEXT, created_at TEXT);
CREATE TABLE IF NOT EXISTS embeddings (key TEXT PRIMARY KEY, model TEXT, vector BLOB);
""",
         # отпечаток весов и версия сервера: под тем же именем модели могут оказаться новые веса
         "ALTER TABLE answers ADD COLUMN version TEXT;"]


class NewerDatabase(RuntimeError):
    """Базу открывала более новая версия сервиса, старый код может ее испортить."""


def version(conn: sqlite3.Connection) -> int:
    return conn.execute("PRAGMA user_version").fetchone()[0]


def connect(path: Path | str, migrations: list[str]) -> sqlite3.Connection:
    """Соединение с базой, схема которой доведена до последней миграции."""
    conn = sqlite3.connect(path, timeout=LOCK_TIMEOUT)
    if version(conn) > len(migrations):
        found = version(conn)
        conn.close()
        raise NewerDatabase(f"{path}: схема версии {found}, а код знает только {len(migrations)}. Обновите сервис.")
    if version(conn) < len(migrations):
        _migrate(conn, migrations)
    return conn


def _migrate(conn: sqlite3.Connection, migrations: list[str]) -> None:
    """Недостающие скрипты и номер версии записываются одной транзакцией: при сбое база остается прежней."""
    conn.autocommit = True                            # иначе executescript сам завершает начатую транзакцию
    try:
        conn.execute("BEGIN IMMEDIATE")               # версия читается под блокировкой: ее мог сменить другой процесс
        for done in range(version(conn), len(migrations)):
            conn.executescript(f"{migrations[done]};\nPRAGMA user_version = {done + 1};")
        conn.execute("COMMIT")
    except sqlite3.Error:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        raise
    finally:
        conn.autocommit = sqlite3.LEGACY_TRANSACTION_CONTROL
