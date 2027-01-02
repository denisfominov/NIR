"""Черновик профиля новой компании: сведения из реестра, описание и сфера из Википедии, типичные факты и темы отрасли,
факты с сайта компании и из статьи о ней.

Из реестра берутся название, ОКВЭД и регион, темы и типичные факты подставляются по отрасли. Если по коду реестра сферу
не определить, она берется из Википедии (`with_article`). Затем языковая модель читает сайт компании (`find_site`) и
статью и выписывает из них продукцию, сырье, покупателей, поставщиков и рынки. Как и
в M4, код сверяет ответ с текстом: если в нем нет ни цитаты, которую привела модель, ни самого названия, факт
отбрасывается. Все это пользователь видит в форме и правит до сохранения.
"""

import ipaddress
import re
import socket
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from dataclasses import replace
from datetime import date
from pathlib import Path
from urllib.parse import urljoin, urlsplit

import httpx
import trafilatura

from backend import factors, vocabulary
from backend.company import catalog, wiki
from backend.company.registry import HEADERS, Record, tidy
from backend.company.schema import USUAL
from backend.llm.client import parse_json
from backend.match.quotes import contains, normalize, words_of
from backend.match.tags import text_factors
from backend.match.text import PhraseMatcher, lemma, morph

PROMPT = Path(__file__).resolve().parents[1] / "llm" / "prompts" / "profile_v2.md"
GROUPS = ("products", "inputs", "customers", "suppliers", "markets")
ABOUT = ("o-kompanii", "about", "o-nas", "company", "kompan")  # так обычно выглядит адрес страницы о компании
OFFER = ("produk", "produc", "catalog", "katalog", "uslug", "servic")                # и о том, что она продает
CONTACTS = ("kontakt", "contact", "rekvizit")
AREAS = {"азия", "европа", "африка", "америка", "евразия", "океания", "снг", "мир", "зарубежье"}
TYPICAL = ("/company/", "/about/", "/o-kompanii/")    # если меню рисует скрипт и ссылок в странице нет
PAGES = 6                                             # страниц сайта вместе с главной
PAGE_CHARS = 5000                                     # из одной страницы, чтобы каталог не вытеснил остальное
SITE_CHARS = 15_000
PART = 5000                                           # столько текста помещается в один запрос к модели
PAGE_BYTES = 3_000_000


class SiteError(RuntimeError):
    """Сайт не прочитан, причина показывается пользователю."""


def from_registry(record: Record) -> dict:
    """Профиль в виде словаря: название, отрасль, регион, темы и типичные факты отрасли. У компании из Википедии нет
    ИНН и записи в реестре, id она получит при сохранении."""
    listed = [{"id": "registry", "title": "Реестр ФНС", "url": record.url, "accessed": date.today().isoformat()}] \
        if record.inn else []
    return {"id": f"inn-{record.inn}" if listed else "new", "name": tidy(record.title),
            "aliases": [" ".join(record.title.replace('"', " ").split())] if listed else [], "inn": record.inn or None,
            "okved": record.okved, "region": record.region, "description": record.activity,
            "topics": [{"key": key, "reason": USUAL, "source": "registry" if listed else catalog.SOURCE}
                       for key in catalog.topics(record.okved)],
            **catalog.typical(record.okved, record.activity), "sources": [*listed, catalog.source()]}


def with_article(record: Record, known: dict) -> tuple[Record, dict]:
    """Запись реестра со сферой из Википедии и сама статья. Код реестра важнее, если по нему видно, чем занимается
    компания. Когда при этом статья о другой отрасли, она, скорее всего, об одноименной компании и не нужна. Хватает
    согласия слов статьи или модели: сеть супермаркетов «Вкусвилл» модель отнесла к продуктам питания."""
    sphere = wiki.sphere(known) if known else ""
    if wiki.clear(record.okved):
        told = {sphere, wiki.sphere(known | {"industry": ""})} if known else {}
        same = factors.industry_of(record.okved) in map(factors.industry_of, told)
        return record, known if same else {}
    return (replace(record, okved=sphere, activity="") if sphere else record), known


def _check(url: str) -> None:
    """Адрес из формы открывает сервер, поэтому внутренние адреса сети не принимаются."""
    try:
        parts = urlsplit(url)
        known = socket.getaddrinfo(parts.hostname, None) if parts.scheme in ("http", "https") else []
    except (OSError, ValueError):                         # имени нет или адрес испорчен: «http://[abc»
        known = []
    if not known or not all(ipaddress.ip_address(row[4][0]).is_global for row in known):
        raise SiteError("Такого сайта нет. Проверьте адрес.")


def _page(http: httpx.Client, url: str) -> tuple[str, str]:
    """HTML страницы и ее адрес после перенаправлений."""
    for _ in range(5):
        _check(url)
        with http.stream("GET", url) as response:
            if response.is_redirect:
                url = urljoin(url, response.headers["location"]).replace(":443/", "/")
                continue
            response.raise_for_status()
            content = b""
            for part in response.iter_bytes():
                content += part
                if len(content) > PAGE_BYTES:
                    break
            return content.decode(response.encoding or "utf-8", "replace"), url
    raise SiteError("Сайт слишком много раз перенаправляет запрос.")


def _whole(links, url: str) -> set[str]:
    """Полные адреса ссылок страницы `url`. Испорченная ссылка не мешает остальным."""
    found = set()
    for link in links:
        with suppress(ValueError):
            found.add(urljoin(url, str(link)).partition("#")[0])
    return found


def _menu(html: str, url: str) -> set[str]:
    """Адреса, на которые ссылается страница."""
    return _whole(trafilatura.load_html(html).xpath("//a/@href"), url)


def _map(http: httpx.Client, url: str) -> set[str]:
    """Адреса из карты сайта: они нужны, если меню рисует скрипт и ссылок в странице нет."""
    with suppress(httpx.HTTPError, SiteError):
        return _whole(re.findall(r"<loc>\s*([^<\s]+)\s*</loc>", _page(http, urljoin(url, "/sitemap.xml"))[0]), url)
    return set()


def _links(found: set[str], url: str, words: tuple[str, ...]) -> list[str]:
    """Страницы того же сайта, в адресе которых есть одно из слов, самые короткие адреса первыми."""
    return sorted((link for link in found if urlsplit(link).netloc == urlsplit(url).netloc
                   and any(word in urlsplit(link).path.lower() for word in words)), key=lambda link: (len(link), link))


LATIN = dict(zip("абвгдезийклмнопрстуфхцчшщъыьэюя", "a b v g d e z i y k l m n o p r s t u f kh ts ch sh sch".split()
                 + ["", "y", "", "e", "yu", "ya"])) | {"ж": "zh", "ё": "e"}


def guess_sites(name: str) -> list[str]:
    """Вероятные адреса сайта по названию: «Станкозавод» – stankozavod.ru и stankozavod.com."""
    words = "".join(LATIN.get(sign, sign) if sign.isalnum() else " " for sign in name.lower()).split()
    hosts = dict.fromkeys(mark.join(words) for mark in ("", "-"))
    return [f"https://{host}.{zone}" for host in hosts if len(host) > 2 and host.isascii() for zone in ("ru", "com")]


def _checked(url: str, name: str, inn: str, http: httpx.Client) -> tuple[bool, str]:
    """Есть ли на главной странице или в контактах этот ИНН, и адрес сайта. Адрес пустой, если на сайте нет ни ИНН, ни
    названия компании в заголовке страницы."""
    with suppress(httpx.HTTPError, SiteError, AttributeError, ValueError):
        html, url = _page(http, url)
        title = " ".join(trafilatura.load_html(html).xpath("//title//text()"))
        if inn in html:
            return True, url
        for link in _links(_menu(html, url), url, CONTACTS + ABOUT)[:3]:
            with suppress(httpx.HTTPError, SiteError):
                if inn in _page(http, link)[0]:
                    return True, url
        return False, url if f" {words_of(name.lower())} " in f" {words_of(title.lower())} " else ""
    return False, ""


def gone(url: str) -> bool:
    """Адреса больше нет: в Викиданных остаются сайты, от которых компания отказалась."""
    with suppress(SiteError):
        _check(url)
        return False
    return True


def find_site(name: str, inn: str, http: httpx.Client | None = None, old: str = "") -> tuple[str, bool]:
    """Сайт компании по названию и признак, что на нем указан ее ИНН. Без ИНН сайт – только предположение: lenta.ru
    принадлежит не торговой сети. Вместо исчезнувшего адреса `old` проверяется и то же имя в других зонах."""
    http = http or httpx.Client(headers=HEADERS, timeout=6)
    with ThreadPoolExecutor(4) as pool:
        found = list(pool.map(lambda url: _checked(url, name, inn, http), dict.fromkeys(
            [*guess_sites(name), *guess_sites(urlsplit(old).netloc.removeprefix("www.").rpartition(".")[0])])))
    sure, url = max(((sure, url) for sure, url in found if url), key=lambda one: one[0], default=(False, ""))
    return url, sure


def _home(http: httpx.Client, url: str) -> tuple[str, str]:
    """Главная страница. Если сайт не ответил вовремя, он спрашивается еще раз."""
    with suppress(httpx.TimeoutException):
        return _page(http, url)
    return _page(http, url)


def site_text(url: str, http: httpx.Client | None = None) -> str:
    """Текст страниц о компании и о ее продукции, если ссылки на них есть и открываются, и главной страницы."""
    url = url.strip() if "://" in url else f"https://{url.strip()}"
    http = http or httpx.Client(headers=HEADERS, timeout=15)
    try:
        html, url = _home(http, url)
        for listed in (_menu, lambda html, url: _map(http, url)):
            found = listed(html, url)
            if links := [*_links(found, url, ABOUT)[:1], *_links(found, url, OFFER)[:PAGES - 2]]:
                break
    except httpx.HTTPStatusError as error:
        raise SiteError(f"Сайт не отдает страницы программам (код {error.response.status_code}).") from error
    except (httpx.HTTPError, httpx.InvalidURL, AttributeError, ValueError) as error:
        if "CERTIFICATE" in str(error):
            raise SiteError("Сервис не доверяет сертификату сайта. Откройте сайт в браузере и вставьте текст о "
                            "компании в форму.") from error
        raise SiteError("Сайт не открылся. Проверьте адрес.") from error
    pages = []
    for link in dict.fromkeys(links or [urljoin(url, path) for path in TYPICAL]):
        with suppress(httpx.HTTPError, httpx.InvalidURL, SiteError, ValueError):
            pages.append(_page(http, link)[0])
    texts = [(trafilatura.extract(page, favor_recall=True, include_comments=False) or "")[:PAGE_CHARS]
             for page in (*pages, html)]
    text = "\n".join(dict.fromkeys("\n".join(texts).splitlines()))[:SITE_CHARS]      # меню повторяется на страницах
    if len(text) < 100:
        raise SiteError("На сайте не нашлось текста о компании.")
    return text


def _adjective(word: str) -> bool:
    return any(form.tag.POS == "ADJF" for form in morph().parse(word))


def _phrases(fact: dict) -> list[str]:
    """Фразы для поиска: сам факт, если он короткий, и фразы модели, кроме обрывков. Обрывок – это прилагательное
    («малый» от «малый и средний бизнес») или существительное без него («подпись» от «электронная подпись»): по ним
    нашлись бы чужие новости."""
    own = str(fact["value"]).lower().split()
    phrases = [" ".join(own)] if len(own) <= 4 else []
    for term in (str(term).strip() for term in fact.get("terms") or []):
        rest = [word for word in own if lemma(word) != lemma(term)]
        torn = _adjective(term) or 0 < len(rest) < len(own) and all(map(_adjective, rest))
        if " " in term or not torn:
            phrases.append(term)
    unique = {phrase.lower(): phrase for phrase in reversed(phrases)}          # «Индия» и «индия» – одна фраза
    return [phrase for phrase in reversed(unique.values()) if 2 < len(phrase) < 40]


def read_site(client, name: str, text: str, source: str = "site",
              said: str = "Текст сайта") -> tuple[dict[str, list[dict]], int]:
    """Факты из всего текста сайта или статьи: длинный текст модель читает по частям, повторы отбрасываются."""
    facts, dropped = {group: {} for group in GROUPS}, 0
    for start in range(0, len(text), PART):
        found, wrong = _read_part(client, name, text[start:start + PART], source, said)
        dropped += wrong
        for group in GROUPS:
            for fact in found[group]:
                facts[group].setdefault(fact["value"].lower(), fact)
    return {group: list(found.values()) for group, found in facts.items()}, dropped


def _read_part(client, name: str, text: str, source: str, said: str) -> tuple[dict[str, list[dict]], int]:
    """Факты с сайта, у которых в тексте есть цитата или само название факта, и сколько фактов отброшено. Из длинного
    перечисления модель цитирует начало и свой пункт, пропуская середину, такая цитата дословной не бывает."""
    answer = parse_json(client.chat([{"role": "system", "content": PROMPT.read_text(encoding="utf-8")},
                                     {"role": "user", "content": f"Компания: {name}\n\n{said}:\n{text}"}]))
    page, found, dropped = normalize(text), {}, 0
    for group in GROUPS:
        facts = [fact for fact in answer.get(group) or [] if isinstance(fact, dict) and fact.get("value")]
        found[group] = [{"value": str(fact["value"]), "source": source, "terms": _phrases(fact)} for fact in facts
                        if contains(page, normalize(str(fact.get("quote", "")).strip(" .,;:\"«»")))
                        or PhraseMatcher({"value": [str(fact["value"])]}).find(text)]
        dropped += len(facts) - len(found[group])
    return found, dropped


def is_place(value: str) -> bool:
    """Страна или регион без уточнения: поставщик «Индия» нашел бы все новости об Индии."""
    words = vocabulary.load()
    return value.strip().upper() in words["countries"] or value.strip() in words["regions"]


def split_places(markets: list[dict]) -> tuple[list[dict], list[str], list[str]]:
    """Рынки без стран и регионов, страны и регионы. Для мест в профиле есть свои поля, и весят они меньше продукции.
    Части света не нужны совсем: по слову «Азия» нашлись бы новости обо всем подряд."""
    rest, places = [], []
    for fact in markets:
        if AREAS & {lemma(word) for word in fact["value"].split()}:
            continue
        found = [key.split(":", 1) for key in text_factors(fact["value"]) if key.startswith(("country:", "region:"))]
        places += found
        rest += [] if found else [fact]
    return (rest, *(sorted({name for kind, name in places if kind == wanted}) for wanted in ("country", "region")))


def site_source(url: str, number: int = 0) -> dict:
    """Запись для списка источников профиля: на нее ссылаются факты с сайта. `number` – какой это адрес по счету."""
    kind, title = (f"site{number + 1}", "Страница о компании") if number else ("site", "Сайт компании")
    return {"id": kind, "title": title, "url": url if "://" in url else f"https://{url}",
            "accessed": date.today().isoformat()}
