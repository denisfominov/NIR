"""Отметки пользователя «полезно», «средне», «неважно» и чему сервис по ним учится.

Отметка хранится вместе с фактами профиля, по которым новость попала в ленту, и работает двумя способами:

- сразу меняет веса этих фактов для компании (`fact_weights`): если новости о ключевой ставке отмечены «неважно»,
  следующие новости о ней встанут ниже;
- после дообучения (`backend/service/training.py` или кнопка на странице) попадает в обучающую выборку модели M5 для
  ленты.

Вместе с отметкой сохраняются момент и период ленты: при обучении признаки новости считаются по тому же окну
новостей, что видел пользователь (BM25 и его нормировка зависят от всего окна). Отметка относится к новости, а не к
одной записи: повторы из других лент (`store.members`) не получают второй отметки. Файл отдельный от базы новостей:
базу перезаписывают сборщик и слияние с облачной копией.

Отметки – данные сервиса, в эксперименте они не участвуют.
"""

import json
import sqlite3
from collections import defaultdict
from datetime import datetime, timezone

from backend import db
from backend.config import get_settings

GRADES = {"useful": 1.0, "medium": 0.5, "useless": 0.0}
PRIOR = 3          # на каждом факте как будто уже стоят три отметки «средне», поэтому одна отметка меняет вес немного
# какие факты меняет отметка с названной причиной. Уже известная новость была по делу, веса она не меняет
BLAME = {"sense": ("term", "rival", "name"), "general": ("topic", "industry"), "market": ("geo", "term"), "known": ()}
MIGRATIONS = ["""CREATE TABLE IF NOT EXISTS marks (company_id TEXT, news_id TEXT, grade TEXT, facts TEXT, at TEXT,
            hours INTEGER, created_at TEXT, PRIMARY KEY (company_id, news_id))""",
              # готовые значения формы профиля, см. ready.py. `key` – значение в начальной форме
              """CREATE TABLE ready_values (part TEXT, key TEXT, value TEXT, terms TEXT, created_at TEXT,
            PRIMARY KEY (part, key))""",
              # недавно открытые ленты, см. ahead.py
              "CREATE TABLE opened (company_id TEXT PRIMARY KEY, hours INTEGER, at TEXT)",
              # журнал показов, см. shown.py
              """CREATE TABLE shown (company_id TEXT, news_id TEXT, action TEXT, method TEXT, at TEXT, hours INTEGER,
            place INTEGER, score REAL, context REAL, version TEXT, created_at TEXT,
            PRIMARY KEY (company_id, news_id, action, method, at))""",
              # почему новость неважна, см. reasons.py
              "ALTER TABLE marks ADD COLUMN reason TEXT NOT NULL DEFAULT ''",
              # последний балл связи каждой пары, см. pairs.py
              """CREATE TABLE pairs (company_id TEXT, news_id TEXT, question TEXT, model TEXT, profile TEXT, score REAL,
            created_at TEXT, PRIMARY KEY (company_id, news_id, question, model))"""]


def connect(path=None) -> sqlite3.Connection:
    conn = db.connect(path or get_settings().news_db_path.with_name("feedback.db"), MIGRATIONS)
    conn.row_factory = sqlite3.Row
    return conn


def save(conn, company_id: str, news_id: str, grade: str, facts: list[str], at: datetime, hours: int, same=(),
         reason: str = "") -> None:
    """Новая отметка заменяет прежнюю, в том числе поставленную на повтор новости (`same`), пустая снимает ее."""
    with conn:
        conn.executemany("DELETE FROM marks WHERE company_id = ? AND news_id = ?",
                         [(company_id, other) for other in {news_id, *same}])
        if grade:
            conn.execute("INSERT INTO marks VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                         (company_id, news_id, grade, json.dumps(sorted(set(facts)), ensure_ascii=False),
                          at.isoformat(), hours, datetime.now(timezone.utc).isoformat(timespec="seconds"),
                          reason if grade == "useless" else ""))


def clear(conn, company_id: str) -> None:
    """Снимает все отметки компании, веса фактов возвращаются к исходным. Журнал ее показов тоже удаляется."""
    with conn:
        conn.execute("DELETE FROM marks WHERE company_id = ?", (company_id,))
        conn.execute("DELETE FROM shown WHERE company_id = ?", (company_id,))


def marks(conn, company_id: str = "") -> list[sqlite3.Row]:
    """Отметки компании или всех компаний в порядке, в котором их ставили."""
    return conn.execute("SELECT * FROM marks WHERE ? IN ('', company_id) ORDER BY created_at",
                        (company_id,)).fetchall()


def blamed(facts: list[str], reason: str) -> list[str]:
    """Факты, к которым относится отметка. Без причины или если названной причине ни один не подходит – все."""
    if reason not in BLAME:
        return facts
    found = [fact for fact in facts if fact.split(":")[0] in BLAME[reason]]
    return found or (facts if BLAME[reason] else [])


def fact_weights(conn, company_id: str) -> dict[str, float]:
    """Множители к весам фактов профиля: 1 – отметок нет или они средние, ближе к 2 – новости по факту полезны,
    ближе к 0 – неважны. Это удвоенное сглаженное среднее отметок факта."""
    return weights_of([(blamed(json.loads(row["facts"]), row["reason"]), row["grade"])
                       for row in marks(conn, company_id)])


def weights_of(marked: list[tuple[list[str], str]]) -> dict[str, float]:
    """Множители фактов по отметкам: факты новости и ее отметка."""
    grades = defaultdict(list)
    for facts, grade in marked:
        for fact in facts:
            grades[fact].append(GRADES[grade])
    return {fact: 2 * (PRIOR * GRADES["medium"] + sum(found)) / (PRIOR + len(found))
            for fact, found in grades.items()}
