import sqlite3

import pytest

from backend import db
from backend.news import store

FIRST = "CREATE TABLE IF NOT EXISTS notes (id INTEGER PRIMARY KEY);"
SECOND = "ALTER TABLE notes ADD COLUMN text TEXT;"


def columns(conn, table):
    return [row[1] for row in conn.execute(f"PRAGMA table_info({table})")]


def test_old_database_gets_only_new_migrations(tmp_path):
    path = tmp_path / "a.db"
    old = sqlite3.connect(path)                       # создана до миграций: таблица есть, номера версии нет
    old.executescript(FIRST + "INSERT INTO notes VALUES (7);")
    old.close()
    db.connect(path, [FIRST]).close()
    conn = db.connect(path, [FIRST, SECOND])
    assert columns(conn, "notes") == ["id", "text"] and db.version(conn) == 2
    assert conn.execute("SELECT id FROM notes").fetchall() == [(7,)]
    assert db.version(db.connect(path, [FIRST, SECOND])) == 2


def test_failed_migration_changes_nothing(tmp_path):
    path = tmp_path / "a.db"
    with pytest.raises(sqlite3.Error):
        db.connect(path, [FIRST, SECOND + "ОШИБКА;"])
    assert not columns(sqlite3.connect(path), "notes")
    conn = db.connect(path, [FIRST])
    assert columns(conn, "notes") == ["id"] and db.version(conn) == 1


def test_database_of_newer_version_is_refused(tmp_path):
    db.connect(tmp_path / "a.db", [FIRST, SECOND]).close()
    with pytest.raises(db.NewerDatabase):
        db.connect(tmp_path / "a.db", [FIRST])


def test_news_database_has_version(tmp_path):
    assert db.version(store.connect(tmp_path / "news.db")) == len(store.MIGRATIONS)


def test_two_processes_migrate_once(tmp_path):
    path, late = tmp_path / "a.db", sqlite3.connect(tmp_path / "a.db")
    db.connect(path, [FIRST, SECOND]).close()         # пока второй процесс ждал, первый все сделал
    db._migrate(late, [FIRST, SECOND])
    assert db.version(late) == 2 and columns(late, "notes") == ["id", "text"]
