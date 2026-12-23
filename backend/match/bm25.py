"""M1 – BM25 (Robertson, Zaragoza, 2009): запрос из слов профиля, документ – текст новости. Слова приведены к
начальной форме, служебные отброшены.

Метод нужен в трех местах: как бейзлайн, как второй источник кандидатов M4 и как признак M5. По нему же упорядочены
результаты поиска на странице.
"""

import math
from collections import Counter
from datetime import datetime
from functools import lru_cache

from backend.company.schema import CompanyProfile
from backend.match.tags import news_text, published
from backend.match.text import lemma, morph, words

SERVICE_POS = {"PREP", "CONJ", "PRCL", "NPRO", "INTJ", "PRED"}


@lru_cache(maxsize=200_000)
def is_content(word: str) -> bool:
    return len(word) > 1 and morph().parse(word)[0].tag.POS not in SERVICE_POS


def content_lemmas(text: str) -> list[str]:
    """Леммы без предлогов, союзов, частиц и местоимений."""
    return [lemma(word) for word in words(text) if is_content(word)]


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


@lru_cache(maxsize=1)
def index_of(texts: tuple[str, ...]) -> BM25:
    """Индекс новостей окна. Он один на все компании, поэтому последний запоминается."""
    return BM25([content_lemmas(text) for text in texts])


def by_bm25(company: CompanyProfile, items, now: datetime, k: int = 10) -> list[str]:
    items = [item for item in items if published(item) <= now.isoformat()]
    index = index_of(tuple(news_text(item) for item in items))
    query = profile_query(company)
    scored = [(index.score(query, i), item) for i, item in enumerate(items)]
    scored = [(s, item) for s, item in scored if s > 0]
    # при равном балле выше более свежая новость, как у остальных методов
    scored.sort(key=lambda pair: (published(pair[1]), pair[1]["id"]), reverse=True)
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [item["id"] for _, item in scored[:k]]
