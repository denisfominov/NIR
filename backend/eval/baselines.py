"""Бейзлайны для сравнения с методом по профилю.

- M0 `by_freshness` – самые свежие новости, профиль не используется. Нижняя граница.
- `by_name` – новости, где компания названа, самые свежие сверху. Так работают оповещения по упоминаниям.
- `by_query` – запрос мониторинга: новости, где есть название компании или фраза из ее продуктов, сырья, рынков,
  покупателей и поставщиков, самые свежие сверху. Так аналитик настраивает запрос в системе мониторинга СМИ:
  список ключевых слов через ИЛИ, выдача по дате.
- M1 `by_bm25` – классический поиск: запрос из слов профиля, документ – текст новости, ранжирование BM25
  (Robertson, Zaragoza, 2009) по леммам без служебных слов.

У всех методов один вход (компания, новости, момент «сейчас», k) и один выход – id новостей по порядку.
"""

import math
from collections import Counter
from datetime import datetime
from functools import lru_cache

from backend.company.schema import CompanyProfile
from backend.match.score import matcher_for
from backend.match.tags import news_text
from backend.match.text import _morph, lemma, words

SERVICE_POS = {"PREP", "CONJ", "PRCL", "NPRO", "INTJ", "PRED"}


@lru_cache(maxsize=200_000)
def _is_content(word: str) -> bool:
    return len(word) > 1 and _morph().parse(word)[0].tag.POS not in SERVICE_POS


def content_lemmas(text: str) -> list[str]:
    """Леммы без предлогов, союзов, частиц и местоимений."""
    return [lemma(word) for word in words(text) if _is_content(word)]


def _published(item) -> str:
    return item.get("published_at") or item.get("fetched_at") or ""


def _newest_first(items):
    return sorted(items, key=lambda item: (_published(item), item["id"]), reverse=True)


def by_freshness(company: CompanyProfile, items, now: datetime, k: int = 10) -> list[str]:
    return [item["id"] for item in _newest_first(items) if _published(item) <= now.isoformat()][:k]


def by_name(company: CompanyProfile, items, now: datetime, k: int = 10) -> list[str]:
    names = matcher_for(company).names
    return [item["id"] for item in _newest_first(items)
            if _published(item) <= now.isoformat() and names.find(news_text(item))][:k]


def by_query(company: CompanyProfile, items, now: datetime, k: int = 10) -> list[str]:
    matcher = matcher_for(company)
    found = []
    for item in _newest_first(items):
        if _published(item) > now.isoformat():
            continue
        text = news_text(item)
        if matcher.names.find(text) or matcher.terms.find(text):
            found.append(item["id"])
            if len(found) == k:
                break
    return found


def profile_query(company: CompanyProfile) -> list[str]:
    """Слова профиля для запроса: имена, описание, факты и их фразы. Повторы оставлены: BM25 учтет их как вес."""
    parts = [company.name, *company.aliases, company.description]
    for group in (company.products, company.inputs, company.markets, company.customers, company.suppliers):
        for fact in group:
            parts += [fact.value, *fact.terms]
    return content_lemmas(" ".join(parts))


class BM25:
    def __init__(self, documents: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.lengths = [len(doc) for doc in documents]
        self.average = sum(self.lengths) / len(documents) if documents else 0.0
        self.counts = [Counter(doc) for doc in documents]
        frequency = Counter(term for doc in documents for term in set(doc))
        n = len(documents)
        self.idf = {term: math.log(1 + (n - df + 0.5) / (df + 0.5)) for term, df in frequency.items()}

    def score(self, query: list[str], index: int) -> float:
        counts, length = self.counts[index], self.lengths[index]
        total = 0.0
        for term, weight in Counter(query).items():
            tf = counts.get(term, 0)
            if tf:
                norm = tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * length / self.average))
                total += weight * self.idf[term] * norm
        return total


def by_bm25(company: CompanyProfile, items, now: datetime, k: int = 10) -> list[str]:
    items = [item for item in items if _published(item) <= now.isoformat()]
    index = BM25([content_lemmas(news_text(item)) for item in items])
    query = profile_query(company)
    scored = [(index.score(query, i), item) for i, item in enumerate(items)]
    scored = [(s, item) for s, item in scored if s > 0]
    # при равном балле выше более свежая новость, как у остальных методов
    scored.sort(key=lambda pair: (_published(pair[1]), pair[1]["id"]), reverse=True)
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [item["id"] for _, item in scored[:k]]
