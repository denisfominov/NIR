"""Поиск компании по названию или ИНН в открытых сервисах ФНС, без ключей и регистрации.

В ГИР БО (`bo.nalog.gov.ru`, бухгалтерская отчетность) есть код ОКВЭД, по нему сервис узнает отрасль. Компаний с
закрытой отчетностью в нем нет, для них берется ЕГРЮЛ (`egrul.nalog.ru`): название и регион, а сферу деятельности
пользователь выбирает сам.
"""

import re
import time
from dataclasses import dataclass
from functools import partial
from io import BytesIO

import httpx
from pypdf import PdfReader
from pypdf.errors import PyPdfError

from backend import vocabulary
from backend.match.text import ambiguous

BFO = "https://bo.nalog.gov.ru"
EGRUL = "https://egrul.nalog.ru"
ROWS = 20                                             # строк в ответе каждого реестра
LIMIT = 10                                            # строк в ответе сервиса
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; news-ranking research)", "Accept": "application/json"}
LEGAL = r"(?:(?:МК)?(?:ООО|ПАО|АО)|ОАО|ЗАО|НАО|ФГУП|ГУП|МУП|АНО|НКО|СПК|(?:ФГ|Г|М)(?:Б|К|А)(?:О?У\w?))"
# «ГУП РК "ВОДА КРЫМА"»: между формой и названием в кавычках стоит регион
BEFORE = re.compile(rf"^{LEGAL}\s+[^\"«„“]{{1,25}}(?=[\"«„“])", re.I)
FORMS = re.compile(rf"^(?:{LEGAL}\s+)?"
                   r"(?:(?:ТД|КЗ|УК|ГК|ГМК|НПО|НПП|НПК|ПО|ПКФ|АК|СЗ)\s+(?=\S{4}))?")
TAIL = re.compile(r"\s+(?:СЗ|ИМ\.?\s.+)$", re.I)     # «ПИК СЗ», «Татнефть им. В.Д. Шашина»: в новостях так не пишут
COMMON = {"республика", "область", "край", "автономная", "народная", "федеральная", "территория"}
ACTIVITY = re.compile(r"вида\s+деятельности\s+(\d\d(?:\.\d{1,2}){0,3})\s+(.+?)\s+\d+\s+ГРН", re.S)      # строка выписки
FOOTER = re.compile(r"Страница\s+\d+\s+из\s+Выписка из ЕГРЮЛ\s+\S+\s+\S+\s+ОГРН\s+\d+\s+\d+")       # между страницами
LATER = "Повторите через несколько минут или введите данные вручную."
_seen: dict[str, "Record"] = {}                       # найденное в поиске: при выборе компании реестр не спрашивается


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


def right_inn(inn: str) -> bool:
    """Верна ли контрольная цифра ИНН юридического лица. Код налогового органа не бывает нулевым."""
    if not re.fullmatch(r"\d{10}", inn) or inn.startswith("0000"):
        return False
    return sum(int(a) * b for a, b in zip(inn, (2, 4, 10, 3, 5, 9, 4, 6, 8))) % 11 % 10 == int(inn[9])


def tidy(title: str) -> str:
    """Название, как его пишут в новостях: ООО "КЗ "РОСТСЕЛЬМАШ" – «Ростсельмаш», «АБРАУ-ДЮРСО» – «Абрау-Дюрсо». Слова
    до четырех букв остаются заглавными, обычно это аббревиатуры. Слово из четырех букв, которое есть в словаре, пишется
    как слово: «Вода Крыма»."""
    bare = " ".join(re.sub(r"[\"«»„“”]", " ", BEFORE.sub("", title)).split())
    name = TAIL.sub("", FORMS.sub("", bare))
    return " ".join(_written(word) if word.isupper() and (len(word) > 4 or len(word) == 4 and ambiguous(word)) else word
                    for word in name.split())


def _written(word: str) -> str:
    """Слово из заглавных букв, как его пишут: через дефис с большой буквы идет каждая часть, кроме предлога."""
    if "-" not in word:
        return word.capitalize()
    return "-".join(part.lower() if part == "НА" else part.capitalize() if len(part) > 3 else part
                    for part in word.split("-"))


def _low(text: str) -> str:
    return text.lower().replace("ё", "е")


def region_of(text: str) -> str:
    """Регион словаря по записи реестра: «РОСТОВСКАЯ», «Чувашская Республика - Чувашия»."""
    asked = set(re.findall(r"[а-яе]+", _low(text))) - COMMON
    names = {name: len(asked & set(re.findall(r"[а-яе]+", _low(name)))) for name in vocabulary.load()["regions"]}
    best = max(names, key=names.get)
    return best if names[best] else ""


def _plain(text: str | None) -> str:
    return re.sub(r"<[^>]+>", "", text or "")         # найденное слово сервис выделяет тегом <strong>


def _from_bfo(http: httpx.Client, query: str) -> list[Record]:
    answer = http.get(f"{BFO}/advanced-search/organizations/search", params={"query": query, "page": 0, "size": ROWS})
    return [Record(_plain(row["inn"]), _plain(row["shortName"]), region_of(row.get("region") or ""),
                   row.get("statusCode") == "ACTIVE", row.get("okved2") or "",
                   url=f"{BFO}/organizations-card/{row['id']}")
            for row in answer.raise_for_status().json()["content"]]


def _from_egrul(http: httpx.Client, query: str) -> list[Record]:
    answer = http.post(EGRUL, data={"query": query})
    if "captchaSearch" in answer.text:                # так сервис отвечает после десятка запросов подряд
        raise RegistryError(f"ЕГРЮЛ временно ограничил число запросов. {LATER}")
    asked = answer.raise_for_status().json()
    for _ in range(10):                               # ответ готовится, до этого сервис возвращает status = wait
        found = http.get(f"{EGRUL}/search-result/{asked['t']}").raise_for_status().json()
        if "rows" in found:
            return [Record(row["i"], row.get("c") or row["n"], region_of(row.get("rn", "")), "e" not in row)
                    for row in found["rows"] if row.get("k") == "ul" and row.get("i")]
        time.sleep(0.5)
    raise RegistryError(f"ЕГРЮЛ не ответил. {LATER}")


def _order(asked: str, one: Record) -> tuple:
    """Действующие компании выше закрытых, точное название выше похожего, потом те, где больше слов запроса, дальше по
    форме: ПАО, АО, ООО, остальные."""
    name, form = _low(tidy(one.title)), one.title.partition(" ")[0].upper().removeprefix("МК")
    missing = sum(word not in name for word in asked.split())
    return not one.active, name != asked, missing, ("ПАО", "АО", "ООО", form).index(form)


def exact(query: str, one: Record) -> bool:
    """Действующее ПАО с точно таким названием. Искать дальше незачем, и форма ставит его выше статей Википедии."""
    return _order(_low(tidy(query)), one) == (False, False, 0, 0)


def search(query: str, http: httpx.Client | None = None) -> tuple[list[Record], bool]:
    """Компании по названию или ИНН и признак, что ответили все реестры. Последний запрос – с формой ПАО: без нее
    крупная компания теряется среди одноименных и закрытых фирм."""
    http = http or httpx.Client(headers=HEADERS, timeout=8, follow_redirects=True)
    name = tidy(query)
    order = partial(_order, _low(name))
    places = [(_from_bfo, query), (_from_egrul, query), (_from_egrul, f"ПАО {name}")]
    found, problem = {}, None
    for source, text in places[:2] if query.isdigit() else places:
        if query in found or any(exact(query, one) for one in found.values()):
            break                                     # нашлась компания с этим ИНН или ПАО с этим названием
        try:
            for one in filter(lambda one: right_inn(one.inn), source(http, text)):      # в реестре есть и нулевые ИНН
                # по запросу «ПАО S7» ЕГРЮЛ отдает любые ПАО. Запись ГИР БО важнее: в ней есть ОКВЭД
                if text == query or any(word in _low(one.title) for word in _low(name).split()):
                    found.setdefault(one.inn, one)
        except RegistryError as error:
            problem = error
        except (httpx.HTTPError, KeyError, ValueError):
            problem = RegistryError(f"Реестр ФНС не отвечает. {LATER}")
    if problem and not found:
        raise problem
    _seen.update(found)
    return sorted(found.values(), key=order)[:LIMIT], problem is None


def record(inn: str, http: httpx.Client | None = None) -> Record | None:
    """Запись одной компании вместе с названием ее вида деятельности."""
    http = http or httpx.Client(headers=HEADERS, timeout=8, follow_redirects=True)
    found = _seen.get(inn) or next((one for one in search(inn, http)[0] if one.inn == inn), None)
    if found and found.okved:
        try:
            card = http.get(found.url.replace("/organizations-card/", "/nbo/organizations/")).raise_for_status().json()
            found.activity = (card.get("okved2") or {}).get("name", "")
        except (httpx.HTTPError, ValueError):
            pass                                      # без названия кода профиль все равно можно собрать
    return found


def activities(inn: str, http: httpx.Client | None = None) -> list[tuple[str, str]]:
    """Коды и названия видов деятельности из выписки ЕГРЮЛ, первым стоит основной. Выписка есть у любой компании, в том
    числе у той, чья отчетность закрыта и о которой нет статьи в Википедии. Из файла берутся только коды: остальное, в
    том числе сведения о людях, не читается и не сохраняется. Пустой список, если ФНС не ответила."""
    http = http or httpx.Client(headers=HEADERS, timeout=15, follow_redirects=True)
    try:
        asked = http.post(EGRUL, data={"query": inn}).raise_for_status().json()
        for _ in range(10):
            found = http.get(f"{EGRUL}/search-result/{asked['t']}").raise_for_status().json()
            if "rows" in found:
                break
            time.sleep(0.5)
        paper = next(row["t"] for row in found["rows"] if row.get("i") == inn)
        if http.get(f"{EGRUL}/vyp-request/{paper}").raise_for_status().json().get("captchaRequired"):
            return []
        for _ in range(15):
            time.sleep(1)
            if http.get(f"{EGRUL}/vyp-status/{paper}").raise_for_status().json().get("status") == "ready":
                break
        content = http.get(f"{EGRUL}/vyp-download/{paper}", headers={"Accept": "*/*"}).raise_for_status().content
        text = "\n".join(page.extract_text() or "" for page in PdfReader(BytesIO(content)).pages)
    except (httpx.HTTPError, PyPdfError, ValueError, KeyError, StopIteration):
        return []
    return [(code, " ".join(name.split())) for code, name in ACTIVITY.findall(FOOTER.sub(" ", text))]
