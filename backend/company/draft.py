"""Черновик профиля новой компании: сведения из реестра, темы ее отрасли и факты с ее сайта.

Из реестра берутся название, ОКВЭД и регион, темы подставляются по отрасли из словаря. Если указан сайт, языковая
модель выписывает из его текста продукцию, сырье, покупателей и рынки. Как и в M4, каждый факт модель подтверждает
цитатой, и факт без цитаты в тексте отбрасывается. Все это пользователь видит в форме и правит до сохранения.
"""

import ipaddress
import socket
from datetime import date
from pathlib import Path
from urllib.parse import urljoin, urlsplit

import httpx
import trafilatura

from backend import factors
from backend.company.registry import HEADERS, Record, tidy
from backend.llm.client import parse_json
from backend.match.quotes import contains, normalize

PROMPT = Path(__file__).resolve().parents[1] / "llm" / "prompts" / "profile_v1.md"
GROUPS = ("products", "inputs", "customers", "markets")
ABOUT = ("o-kompanii", "about", "o-nas", "company", "kompan")  # так обычно выглядит адрес страницы о компании
SITE_CHARS = 6000
PAGE_BYTES = 3_000_000


class SiteError(RuntimeError):
    """Сайт не прочитан, причина показывается пользователю."""


def from_registry(record: Record) -> dict:
    """Профиль в виде словаря: название, отрасль, регион и темы отрасли."""
    industry = factors.industry_of(record.okved)
    label = factors.industry_label(industry)
    return {"id": f"inn-{record.inn}", "name": tidy(record.title), "aliases": [record.title.replace('"', "")],
            "inn": record.inn, "okved": record.okved, "region": record.region, "description": record.activity,
            "topics": [{"key": key, "reason": f"типично для отрасли «{label}»", "source": "registry"}
                       for key in factors.industry_factors(industry)],
            "sources": [{"id": "registry", "title": "Реестр ФНС", "url": record.url,
                         "accessed": date.today().isoformat()}]}


def _check(url: str) -> None:
    """Адрес из формы открывает сервер, поэтому внутренние адреса сети не принимаются."""
    parts = urlsplit(url)
    try:
        known = socket.getaddrinfo(parts.hostname, None) if parts.scheme in ("http", "https") else []
    except (OSError, UnicodeError):
        known = []
    if not known or not all(ipaddress.ip_address(row[4][0]).is_global for row in known):
        raise SiteError("Такого сайта нет. Проверьте адрес.")


def _page(http: httpx.Client, url: str) -> tuple[str, str]:
    """HTML страницы и ее адрес после перенаправлений."""
    for _ in range(5):
        _check(url)
        with http.stream("GET", url) as response:
            if response.is_redirect:
                url = urljoin(url, response.headers["location"])
                continue
            response.raise_for_status()
            content = b""
            for part in response.iter_bytes():
                content += part
                if len(content) > PAGE_BYTES:
                    break
            return content.decode(response.encoding or "utf-8", "replace"), url
    raise SiteError("Сайт слишком много раз перенаправляет запрос.")


def site_text(url: str, http: httpx.Client | None = None) -> str:
    """Текст главной страницы и страницы «О компании», если на нее есть ссылка."""
    url = url.strip() if "://" in url else f"https://{url.strip()}"
    http = http or httpx.Client(headers=HEADERS, timeout=15)
    try:
        html, url = _page(http, url)
        links = (urljoin(url, str(link)) for link in trafilatura.load_html(html).xpath("//a/@href"))
        about = next((link for link in links if urlsplit(link).netloc == urlsplit(url).netloc
                      and any(word in urlsplit(link).path.lower() for word in ABOUT)), None)
        pages = [html, _page(http, about)[0]] if about else [html]
    except (httpx.HTTPError, AttributeError) as error:
        raise SiteError("Сайт не открылся. Проверьте адрес или заполните профиль вручную.") from error
    texts = [trafilatura.extract(page, favor_recall=True, include_comments=False) or "" for page in reversed(pages)]
    text = "\n".join(texts)[:SITE_CHARS]
    if len(text) < 100:
        raise SiteError("На сайте не нашлось текста о компании. Заполните профиль вручную.")
    return text


def read_site(client, name: str, text: str) -> tuple[dict[str, list[dict]], int]:
    """Факты с сайта, у которых цитата есть в тексте, и сколько фактов отброшено."""
    answer = parse_json(client.chat([{"role": "system", "content": PROMPT.read_text(encoding="utf-8")},
                                     {"role": "user", "content": f"Компания: {name}\n\nТекст сайта:\n{text}"}]))
    page, found, dropped = normalize(text), {}, 0
    for group in GROUPS:
        facts = [fact for fact in answer.get(group) or [] if isinstance(fact, dict) and fact.get("value")]
        found[group] = [{"value": str(fact["value"]), "source": "site",
                         "terms": [str(term) for term in fact.get("terms") or [] if 2 < len(str(term)) < 40]}
                        for fact in facts if contains(page, normalize(str(fact.get("quote", "")).strip(" .,;:\"«»")))]
        dropped += len(facts) - len(found[group])
    return found, dropped


def site_source(url: str) -> dict:
    """Запись для списка источников профиля: на нее ссылаются факты с сайта."""
    return {"id": "site", "title": "Сайт компании", "url": url if "://" in url else f"https://{url}",
            "accessed": date.today().isoformat()}
