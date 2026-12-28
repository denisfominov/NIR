"""Факторы новости по словарю: отрасли и подотрасли, темы, страны, регионы.

Ключи факторов те же, что в профиле компании: `industry:<ключ>`, `branch:<ключ>`, ключ темы (`key_rate`,
`commodities:metals`), `country:<СТРАНА>`, `region:<регион>`. Поэтому новость и компанию можно сравнивать напрямую.
Еще два ключа – признаки самой новости: `sign:home` (речь о России) и `sign:aside` (происшествие, война, спорт).
"""

import re
from functools import lru_cache

from backend import factors, vocabulary
from backend.match.text import PhraseMatcher

HOME, ASIDE = "sign:home", "sign:aside"
# «Москва. 15 декабря. INTERFAX.RU -», «15 декабря, Минск /БЕЛТА/.» – место редакции, а не события
DATELINE = re.compile(r"^(?:Москва\. \d{1,2} [а-я]+\.(?= INTERFAX)|\d{1,2} [а-я]+, [А-Я][а-я-]+(?= /))", re.M)
FACTOR_KEY = {"industries": factors.industry, "branches": factors.branch, "topics": str, "countries": factors.country,
              "regions": factors.region, "signs": "sign:{}".format}


def news_text(item) -> str:
    # части с новой строки: так начало анонса считается началом предложения (см. `text.looks_proper`)
    return "\n".join(part for part in (item.get("title", ""), item.get("summary", ""), item.get("body", "")) if part)


def published(item) -> str:
    """Время публикации, а если лента его не указала – время сбора."""
    return item.get("published_at") or item.get("fetched_at") or ""


@lru_cache(maxsize=1)
def vocabulary_matcher() -> PhraseMatcher:
    raw = vocabulary.load()
    phrases = {}
    for section, to_key in FACTOR_KEY.items():
        for key, entry in raw[section].items():
            phrases[to_key(key)] = entry["words"] if isinstance(entry, dict) else entry
    return PhraseMatcher(phrases)


@lru_cache(maxsize=100_000)
def text_factors(text: str) -> dict[str, list[str]]:
    """{фактор: [фрагменты текста, по которым он найден]}. От компании не зависит, поэтому считается один раз на
    новость. Словарь из кэша общий, изменять его нельзя."""
    return vocabulary_matcher().find(text)


def news_factors(item) -> dict[str, list[str]]:
    return text_factors(DATELINE.sub("", news_text(item)))
