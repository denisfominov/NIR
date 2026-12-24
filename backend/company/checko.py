"""Сведения о компании из Чекко (https://checko.ru/integration/api): сайт, дополнительные виды деятельности и
госконтракты.

Нужен ключ API (`CHECKO_API_KEY` в `.env`), бесплатно дается 100 запросов в сутки, на одну компанию уходит три. Без
ключа или при ошибке сервиса профиль собирается без этих сведений. Берутся только данные организации: руководителей,
учредителей и телефоны сервис не читает и не хранит.
"""

from collections import Counter
from datetime import date

import httpx

from backend.company import catalog
from backend.company.registry import tidy
from backend.config import get_settings
from backend.match.text import PhraseMatcher

URL = "https://api.checko.ru/v2"
SOURCE = "checko"
CARDS: dict[str, dict] = {}                           # уже полученные сведения: форма спрашивает о компании дважды
PARTNERS = 3                                          # крупнейших заказчиков в профиле


def source(inn: str) -> dict:
    return {"id": SOURCE, "title": "Чекко: контракты и виды деятельности", "url": f"https://checko.ru/search?query={inn}",
            "accessed": date.today().isoformat()}


def _ask(http: httpx.Client, method: str, **question) -> dict:
    """Ответ метода или пустой словарь. Ключ идет в теле запроса, чтобы не попасть в журналы вместе с адресом."""
    try:
        answer = http.post(f"{URL}/{method}", json={"key": get_settings().checko_api_key, **question})
        data = answer.raise_for_status().json().get("data")
    except (httpx.HTTPError, ValueError, AttributeError):
        return {}
    return data if isinstance(data, dict) else {}


def _contracts(http: httpx.Client, inn: str, law: str, role: str) -> list[dict]:
    """Сто самых дорогих контрактов."""
    data = _ask(http, "contracts", inn=inn, law=law, role=role, sort="-price")
    return next((rows for rows in data.values() if isinstance(rows, list)), [])


def _objects(contracts: list[dict]) -> str:
    return "\n".join(str(one.get("Наим") or "") for contract in contracts for one in contract.get("Объекты") or [])


def _bought(contracts: list[dict], offered: list[dict]) -> list[dict]:
    """Значения справочника, слова которых есть в предметах контрактов: это уже не догадка по отрасли."""
    text = _objects(contracts)
    return [{**fact, "source": SOURCE} for fact in offered if text and PhraseMatcher({"": fact["terms"]}).find(text)]


def card(inn: str, okved: str = "", http: httpx.Client | None = None) -> dict:
    """`site` – адрес сайта, `facts` – факты для профиля по группам, `okved` и `activity` – основной вид деятельности:
    в реестре ФНС его нет у компаний с закрытой отчетностью. Пустой словарь, если ключа нет или Чекко не
    ответил."""
    if not get_settings().checko_api_key:
        return {}
    if inn in CARDS:
        return CARDS[inn]
    http = http or httpx.Client(timeout=10)
    company = _ask(http, "company", inn=inn)
    if not company:
        return {}
    main = company.get("ОКВЭД") or {}
    okved, activity = okved or main.get("Код") or "", main.get("Наим") or ""
    sold, purchases = _contracts(http, inn, "44", "supplier"), _contracts(http, inn, "223", "customer")
    offered = catalog.options(catalog.field(okved))
    activities = " ".join(str(one.get("Наим") or "") for one in company.get("ОКВЭДДоп") or [])
    products = _bought(sold, offered.get("products", []))
    known = {fact["value"] for fact in products}
    products += [{**fact, "source": SOURCE} for fact in catalog.typical(okved, activities)["products"]
                 if fact["value"] not in known]
    spent = Counter()
    for contract in sold:
        spent[tidy((contract.get("Заказ") or {}).get("НаимСокр") or "")] += contract.get("Цена") or 0
    customers = [{"value": name, "source": SOURCE, "terms": [name]} for name, _ in spent.most_common(PARTNERS) if name]
    CARDS[inn] = {"okved": okved, "activity": activity, "site": (company.get("Контакты") or {}).get("ВебСайт") or "",
                  "facts": {"products": products, "customers": customers,
                            "inputs": _bought(purchases, offered.get("inputs", []))}}
    return CARDS[inn]
