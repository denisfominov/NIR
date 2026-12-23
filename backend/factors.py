"""Факторы новости и компании: отрасль и подотрасль по ОКВЭД, темы, страны и регионы словаря (`vocabulary.json`)."""

from functools import lru_cache

from backend import vocabulary

REGULATION = "regulation"

MACRO = {key: entry["description"] for key, entry in vocabulary.load()["topics"].items()}


def industry(key):
    return f"industry:{key}"


def branch(key):
    return f"branch:{key}"


def region(name):
    return f"region:{name}"


def country(name):
    return f"country:{name}"


@lru_cache(maxsize=None)
def _by_okved(section, okved_code):
    """Запись раздела словаря с самым длинным подходящим началом кода."""
    matches = [(len(prefix), key) for key, entry in vocabulary.load()[section].items()
               for prefix in entry["okved"] if (okved_code or "").startswith(prefix)]
    return max(matches)[1] if matches else None


def industry_of(okved_code):
    return _by_okved("industries", okved_code)


def branch_of(okved_code):
    """Подотрасль: у частей широкой отрасли свои слова, чтобы новость о поездах не шла авиакомпании."""
    return _by_okved("branches", okved_code)


def field_of(okved_code, narrow=True):
    """Фактор «дело компании»: подотрасль, а если в словаре ее нет – отрасль."""
    if narrow and branch_of(okved_code):
        return branch(branch_of(okved_code))
    return industry(industry_of(okved_code)) if industry_of(okved_code) else None


def industry_label(key):
    return vocabulary.load()["industries"][key]["name"] if key else None


def field_label(factor):
    """Название по ключу `industry:<ключ>` или `branch:<ключ>`."""
    kind, key = factor.split(":", 1)
    return vocabulary.load()[{"industry": "industries", "branch": "branches"}[kind]][key]["name"]


def industry_factors(key):
    return vocabulary.load()["industries"][key]["factors"] if key else []
