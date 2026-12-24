"""Справочник типичных фактов отрасли: что компании этой отрасли обычно продают, закупают, кому и у кого.

Из него собирается первый вариант профиля новой компании и списки готовых значений в форме. Это предположения по коду
ОКВЭД, поэтому у таких фактов отдельный источник `industry`, форма показывает их пользователю для проверки. Профили
эксперимента справочник не используют.
"""

import json
from datetime import date
from functools import lru_cache
from pathlib import Path

from backend import factors
from backend.match.text import lemmas

SOURCE = "industry"
WIDE = {"transport_logistics": "freight", "it_telecom": "it", "power_utilities": "power",
        "chemicals_pharma": "chemicals"}              # у отрасли, разбитой на подотрасли, своего раздела нет
GUESSED = ("inputs", "customers", "suppliers")        # одинаковы у многих компаний отрасли, продукция – нет


def source() -> dict:
    return {"id": SOURCE, "title": "Типично для отрасли (справочник сервиса)", "accessed": date.today().isoformat()}


@lru_cache
def load() -> dict:
    return json.loads(Path(__file__).with_name("catalog.json").read_text(encoding="utf-8"))


def field(okved: str) -> str:
    """Раздел справочника: подотрасль, а если ее в нем нет – отрасль."""
    branch, industry = factors.branch_of(okved), factors.industry_of(okved)
    return next((key for key in (branch, industry, WIDE.get(industry)) if key in load()["fields"]), "")


def markets() -> list[dict]:
    """Рынки сбыта, общие для всех отраслей. Страны и регионы выбираются в своих полях."""
    return [{"value": value, "source": SOURCE, "terms": terms} for value, terms in load()["markets"].items()]


def options(key: str) -> dict[str, list[dict]]:
    """Готовые значения раздела по группам профиля."""
    return {group: [{"value": value, "source": SOURCE, "terms": terms} for value, terms in found.items()]
            for group, found in load()["fields"].get(key, {}).items()}


def typical(okved: str, activity: str = "") -> dict[str, list[dict]]:
    """Факты для первого варианта профиля. Продукция берется, только если о ней говорит название вида деятельности."""
    found = options(field(okved))
    words = {word for word in lemmas(activity) if len(word) > 3}
    products = [fact for fact in found.get("products", [])
                if words & {word for text in (fact["value"], *fact["terms"]) for word in lemmas(text)}]
    return {"products": products, **{group: found.get(group, []) for group in GUESSED}}
