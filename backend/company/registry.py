"""Поиск компании по названию или ИНН в открытых сервисах ФНС, без ключей и регистрации.

Сначала ГИР БО (`bo.nalog.gov.ru`, бухгалтерская отчетность): там есть код ОКВЭД, по нему сервис узнает отрасль.
Компаний с закрытой отчетностью в нем нет, для них берется ЕГРЮЛ (`egrul.nalog.ru`): название и регион, а код
ОКВЭД пользователь вводит сам.
"""

import re
import time
from dataclasses import dataclass

import httpx

from backend import vocabulary

BFO = "https://bo.nalog.gov.ru"
EGRUL = "https://egrul.nalog.ru"
LIMIT = 10
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; news-ranking research)", "Accept": "application/json"}
FORMS = re.compile(r"^(?:(?:ООО|ПАО|ОАО|ЗАО|НАО|АО|ФГУП|ГУП|МУП)\s+)?(?:(?:ТД|КЗ|УК|ГК|ГМК|НПО|НПП|НПК|ПО|ПКФ|АК)\s+"
                   r"(?=\S{4}))?")
COMMON = {"республика", "область", "край", "автономная", "народная", "федеральная", "территория"}


class RegistryError(RuntimeError):
    """Реестр не ответил или отказал, текст ошибки показывается пользователю."""


@dataclass
class Record:
    inn: str
    title: str              # как в реестре: ООО "СТАНКОЗАВОД"
    region: str             # регион словаря, пустая строка – в словаре его нет
    active: bool
    okved: str = ""
    activity: str = ""      # название кода ОКВЭД
    url: str = EGRUL


def tidy(title: str) -> str:
    """Название, как его пишут в новостях: ООО "КЗ "РОСТСЕЛЬМАШ" – «Ростсельмаш». Слова до четырех букв остаются
    заглавными: обычно это аббревиатуры."""
    name = FORMS.sub("", " ".join(re.sub(r"[\"«»„“”]", " ", title).split()))
    return " ".join(word.capitalize() if len(word) > 4 and word.isupper() else word for word in name.split())


def region_of(text: str) -> str:
    """Регион словаря по записи реестра: «РОСТОВСКАЯ», «Чувашская Республика - Чувашия»."""
    asked = set(re.findall(r"[а-яе]+", text.lower().replace("ё", "е"))) - COMMON
    names = {name: len(asked & set(re.findall(r"[а-яе]+", name.lower().replace("ё", "е"))))
             for name in vocabulary.load()["regions"]}
    best = max(names, key=names.get)
    return best if names[best] else ""


def _plain(text: str | None) -> str:
    return re.sub(r"<[^>]+>", "", text or "")         # найденное слово сервис выделяет тегом <strong>


def _from_bfo(http: httpx.Client, query: str) -> list[Record]:
    answer = http.get(f"{BFO}/advanced-search/organizations/search", params={"query": query, "page": 0, "size": LIMIT})
    return [Record(_plain(row["inn"]), _plain(row["shortName"]), region_of(row.get("region") or ""),
                   row.get("statusCode") == "ACTIVE", row.get("okved2") or "",
                   url=f"{BFO}/organizations-card/{row['id']}")
            for row in answer.raise_for_status().json()["content"]]


def _from_egrul(http: httpx.Client, query: str) -> list[Record]:
    asked = http.post(EGRUL, data={"query": query}).raise_for_status().json()
    if asked.get("captchaRequired"):
        raise RegistryError("ЕГРЮЛ просит подтвердить, что запрос делает человек. Повторите позже или введите данные "
                            "вручную.")
    for _ in range(10):                               # ответ готовится, до этого сервис возвращает status = wait
        found = http.get(f"{EGRUL}/search-result/{asked['t']}").raise_for_status().json()
        if "rows" in found:
            return [Record(row["i"], row.get("c") or row["n"], region_of(row.get("rn", "")), "e" not in row)
                    for row in found["rows"][:LIMIT] if row.get("k") == "ul" and row.get("i")]
        time.sleep(0.5)
    raise RegistryError("ЕГРЮЛ не ответил. Повторите позже.")


def search(query: str, http: httpx.Client | None = None) -> list[Record]:
    """Компании по названию или ИНН, действующие сверху."""
    http = http or httpx.Client(headers=HEADERS, timeout=15, follow_redirects=True)
    try:
        found = _from_bfo(http, query) or _from_egrul(http, query)
    except (httpx.HTTPError, KeyError, ValueError) as error:
        raise RegistryError("Реестр ФНС не отвечает. Повторите позже или введите данные вручную.") from error
    return sorted(found, key=lambda record: not record.active)


def record(inn: str, http: httpx.Client | None = None) -> Record | None:
    """Запись одной компании вместе с названием ее вида деятельности."""
    http = http or httpx.Client(headers=HEADERS, timeout=15, follow_redirects=True)
    found = next((one for one in search(inn, http) if one.inn == inn), None)
    if found and found.okved:
        try:
            card = http.get(found.url.replace("/organizations-card/", "/nbo/organizations/")).raise_for_status().json()
            found.activity = (card.get("okved2") or {}).get("name", "")
        except (httpx.HTTPError, ValueError):
            pass                                      # без названия кода профиль все равно можно собрать
    return found
