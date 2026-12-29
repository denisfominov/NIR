"""Справочник типичных фактов отрасли: что компании этой отрасли обычно продают, закупают, кому и у кого.

Из него собирается первый вариант профиля новой компании и списки готовых значений в форме. Это предположения по коду
ОКВЭД, поэтому у таких фактов отдельный источник `industry`, форма показывает их пользователю для проверки. Профили
эксперимента справочник не используют.

Отдельный список – самые заметные компании каждого вида деятельности. Из него сервис предлагает конкурентов, если в
профиле они не указаны.
"""

import json
from datetime import date
from functools import lru_cache
from pathlib import Path

from backend import factors, vocabulary
from backend.match.bm25 import is_content
from backend.match.text import lemmas

SOURCE = "industry"
WIDE = {"transport_logistics": "freight", "it_telecom": "it", "power_utilities": "power",
        "chemicals_pharma": "chemicals"}              # у отрасли, разбитой на подотрасли, своего раздела нет
ALIEN = {"pharma": "commodities:oil_gas", "chemicals": "healthcare_regulation", "restaurants": "tourism"}
GUESSED = ("inputs", "customers", "suppliers")        # одинаковы у многих компаний отрасли, продукция – нет
# слова из названий кодов ОКВЭД, которые о продукции не говорят: «производство обуви» и «производство бумаги»
COMMON = {"производство", "добыча", "строительство", "перевозка", "образование", "услуга", "продукт", "продукция",
          "изделие", "материал", "товар", "рынок", "газ", "промышленный", "информационный", "медицинский", "торговый"}


def source() -> dict:
    return {"id": SOURCE, "title": "Типично для отрасли (справочник сервиса)", "accessed": date.today().isoformat()}


@lru_cache
def load() -> dict:
    return json.loads(Path(__file__).with_name("catalog.json").read_text(encoding="utf-8"))


def field(okved: str) -> str:
    """Раздел справочника: подотрасль, а если ее в нем нет – отрасль."""
    branch, industry = factors.branch_of(okved), factors.industry_of(okved)
    return next((key for key in (branch, industry, WIDE.get(industry)) if key in load()["fields"]), "")


def topics(okved: str) -> list[str]:
    """Темы, типичные для отрасли. Химия и медицина в словаре – одна отрасль, рестораны и туризм тоже,
    поэтому тема соседней части убирается."""
    return [key for key in factors.industry_factors(factors.industry_of(okved))
            if key != ALIEN.get(factors.branch_of(okved))]


@lru_cache
def _spheres() -> dict[str, tuple[str, ...]]:
    """Первый код сферы и все ее коды. Первым кодом она обозначена, когда ее выбрали в форме или взяли из Википедии."""
    words = vocabulary.load()
    return {entry["okved"][0]: tuple(entry["okved"]) for kind in ("industries", "branches")
            for entry in words[kind].values()}


def _mixed(code: str, chosen: dict) -> bool:
    """Есть ли в сфере другие виды деятельности. В строительстве это и цемент, и жилье: застройщику «Самолет» по первому
    коду сферы доставались конкуренты цементных заводов."""
    same = tuple(chosen["okved"])
    return any(prefix.startswith(_spheres().get(code, ())) and not prefix.startswith(same)
               for entry in load()["competitors"] for prefix in entry["okved"])


def competitors(codes: list[str], names: list[str]) -> list[dict]:
    """Заметные компании того же вида деятельности. Для каждого кода берется список с самым длинным подходящим началом
    кода, сама компания (`names` – ее названия) в него не попадает. Если известна только сфера и в ней несколько видов
    деятельности, конкурентов выбирает пользователь."""
    own = [f" {' '.join(lemmas(name))} " for name in names]
    found: dict[str, list[str]] = {}
    for code in codes:
        fits = [(max(map(len, prefixes)), entry) for entry in load()["competitors"]
                if (prefixes := [prefix for prefix in entry["okved"] if code.startswith(prefix)])]
        chosen = max(fits, key=lambda fit: fit[0])[1] if fits else None
        if chosen and not _mixed(code, chosen):
            found |= chosen["companies"]
    return [{"value": value, "source": SOURCE, "terms": terms} for value, terms in found.items()
            if not any(f" {' '.join(lemmas(term))} " in name for term in terms for name in own)]


def all_competitors() -> list[dict]:
    return [{"value": value, "source": SOURCE, "terms": terms} for entry in load()["competitors"]
            for value, terms in entry["companies"].items()]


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
    words = {word for word in lemmas(activity) if is_content(word)} - COMMON
    products = [fact for fact in found.get("products", [])
                if words & {word for text in (fact["value"], *fact["terms"]) for word in lemmas(text)}]
    return {"products": products, **{group: found.get(group, []) for group in GUESSED}}
