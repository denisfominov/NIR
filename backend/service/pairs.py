"""Последний балл связи каждой пары «компания – новость».

Кэш модели знает только хэш вопроса целиком. После правки профиля вопрос другой, и лента пустела на полторы-две минуты,
хотя почти все прежние ответы еще верны. Здесь балл лежит под номерами компании и новости: пока модель читает новости
заново, лента стоит по прежним баллам. В оценках методов прежние баллы не участвуют, их берет только страница.

По этим же парам можно обучить небольшую модель для первого отбора.
"""

import hashlib
import sqlite3
from datetime import datetime, timezone

from backend.config import get_settings
from backend.match.context import PROMPT_VERSION


def fingerprint(company) -> str:
    return hashlib.sha256(company.model_dump_json().encode()).hexdigest()[:16]


def remember(conn: sqlite3.Connection, company, ids: list[str], scores: dict[str, float]) -> dict[str, float]:
    """Записывает новые баллы `scores` и возвращает прежние для тех новостей из `ids`, у которых новых еще нет."""
    asked, profile = (company.id, PROMPT_VERSION, get_settings().llm_model), fingerprint(company)
    known = {row["news_id"]: (row["profile"], row["score"]) for row in conn.execute(
        "SELECT news_id, profile, score FROM pairs WHERE company_id = ? AND question = ? AND model = ? "
        f"AND news_id IN ({', '.join('?' * len(ids))})", (*asked, *ids))}
    fresh = [(*asked, news_id, profile, score, datetime.now(timezone.utc).isoformat(timespec="seconds"))
             for news_id, score in scores.items() if known.get(news_id) != (profile, score)]
    if fresh:
        with conn:
            conn.executemany("INSERT OR REPLACE INTO pairs (company_id, question, model, news_id, profile, score, "
                             "created_at) VALUES (?, ?, ?, ?, ?, ?, ?)", fresh)
    return {news_id: score for news_id, (_, score) in known.items() if news_id not in scores}


def forget(conn: sqlite3.Connection, company_id: str) -> None:
    with conn:
        conn.execute("DELETE FROM pairs WHERE company_id = ?", (company_id,))
