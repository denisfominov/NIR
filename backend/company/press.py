"""Факты о компании из новостей, которые сервис уже собрал: они есть и у компании, чей сайт закрыт для программ.

Берутся новости, где компания названа в заголовке: в остальных она часто лишь одна из многих. Модель выписывает из них
факты так же, как с сайта, с цитатой (`draft.read_site`).
"""

import re
from datetime import date

from backend.match.text import PhraseMatcher, ambiguous

SOURCE = "news"
SAID = "Новости о компании"                           # так текст назван в запросе к модели
MOST = 15                                             # новостей, от самых свежих
START = 300                                           # знаков от начала каждой: о самой компании говорят там
TEXT_CHARS = 5000


def about(names: list[str], items: list[dict]) -> str:
    """Заголовки и начала новостей, в заголовке которых есть одно из имен компании."""
    matcher = PhraseMatcher({"name": names}, strict=filter(ambiguous, names))
    named = [item for item in items if matcher.find(item["title"])]
    named.sort(key=lambda item: item["published_at"], reverse=True)
    texts = [item["title"] + ". " + re.sub(r"\s+", " ", item["body"] or item["summary"])[:START]
             for item in named[:MOST]]
    return "\n".join(texts)[:TEXT_CHARS]


def source() -> dict:
    return {"id": SOURCE, "title": "Новости, собранные сервисом", "url": None, "accessed": date.today().isoformat()}
