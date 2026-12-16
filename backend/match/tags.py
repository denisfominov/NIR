"""Факторы новости по словарю: отрасли, темы, страны, регионы.

Ключи факторов те же, что в профиле компании: `industry:<ключ>`, ключ темы (`key_rate`, `commodities:metals`),
`country:<СТРАНА>`, `region:<регион>`. Поэтому новость и компанию можно сравнивать напрямую.
"""

from functools import lru_cache

from backend import factors, vocabulary
from backend.match.text import PhraseMatcher

FACTOR_KEY = {"industries": factors.industry, "topics": str, "countries": factors.country, "regions": factors.region}


def news_text(item) -> str:
    return " ".join(part for part in (item.get("title", ""), item.get("summary", ""), item.get("body", "")) if part)


@lru_cache(maxsize=1)
def vocabulary_matcher() -> PhraseMatcher:
    raw = vocabulary.load()
    phrases = {}
    for section, to_key in FACTOR_KEY.items():
        for key, entry in raw[section].items():
            phrases[to_key(key)] = entry["words"] if isinstance(entry, dict) else entry
    return PhraseMatcher(phrases)


def text_factors(text: str) -> dict[str, list[str]]:
    """{фактор: [фрагменты текста, по которым он найден]}."""
    return vocabulary_matcher().find(text)


def news_factors(item) -> dict[str, list[str]]:
    return text_factors(news_text(item))
