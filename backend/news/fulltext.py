"""Полный текст новости со страницы издания.

Большинство лент отдает только заголовок и короткий анонс, а по одному заголовку важность новости для компании
часто не понять. Поэтому страница новости скачивается один раз, текст статьи извлекается библиотекой trafilatura
(Barbaresi, 2021) и хранится в таблице `bodies`. При чтении среза начало статьи (`LEAD_CHARS` знаков) подставляется
в поле `body`, его видят все методы и разметчик.

    uv run python -m backend.news.fulltext --since 2026-12-15

Сборщик (`backend/news/collect.py`) после каждого сбора сам скачивает страницы новостей за последние сутки.

Страницы не скачиваются:
- у зарубежных лент: текст пришлось бы переводить моделью целиком, переводятся только заголовок и анонс;
- у лент из `NO_PAGE`: ТАСС отдает страницу проверки браузера, Финам и Совет ЕС отвечают 403,
  New Retail 401;
- у фотогалерей РБК: их закрывает robots.txt. Остальные страницы статей он разрешает у всех изданий (проверка 24.12.2026
  по 80 последним ссылкам каждого), а паузы, о которых просят издания, соблюдаются (`SLOW`).

Если у главной записи группы повторов текста нет (например, это ТАСС), берется текст другой записи той же группы.
"""

import argparse
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from itertools import zip_longest

import httpx
import trafilatura
from trafilatura.deduplication import LRU_TEST

from backend.news.clean import UNSEEN
from backend.news.sources import ENGLISH
from backend.news.store import connect, utc_now

NO_PAGE = {"tass", "finam", "eu_council", "newretail"}
LEAD_CHARS = 1500
PAUSE_SECONDS = 0.3
# robots.txt этих изданий просит паузу от 1 до 30 секунд, а новостей у них до 30 в день: за один сбор скачивается одна
SLOW = {"stroygaz.ru", "pharmvestnik.ru", "www.comnews.ru", "aviation21.ru"}
# анонсы других новостей под статьей: у Anti-Malware они длиннее самой статьи, и извлекались вместо нее
TEASERS = ['//div[contains(@class, "region-bottom-content")]']
PAYWALL = "Станьте нашим подписчиком"        # SeaNews: вместо закрытой статьи страница предлагает подписку
# под статьями одного издания стоят одни и те же анонсы и реклама: строка из `LINE` знаков и длиннее, которая есть
# хотя бы в `REPEATED` из последних `RECENT` статей издания, к новости не относится. Строка короче может повториться и
# случайно, поэтому нужна в `OFTEN` статьях: так находятся рубрики, телефон и адрес редакции. В первых статьях она
# остается, по ним и видна
LINE, REPEATED, OFTEN, RECENT = 30, 5, 10, 200
# строка из одного времени, адреса страницы или почты, телефона, индекса
NOT_TEXT = re.compile(r"\d{4}-\d\d-\d\dT[\d:+.Z]+|https?://\S+|\S+@\S+\.\w+|[\d\s+().,:-]+")
# строка о другом материале, подписке, снимке, источнике или авторе, а не о событии новости
ASIDE = re.compile(r"[\"«•–— -]*(подробнее\b.{0,20}(материал|сюжет|статье|интервью|«ъ»)|читайте (нас|также|рбк|«?ъ)"
                   r"|по теме\b|другие новости|смотрите также|материалы по теме|подпи(сывайтесь|шитесь|шись)"
                   r"|фото(графии)?\s?[:/©]|©"
                   r"|(источник|автор[ы]?( текста( и фото)?)?|теги|корреспондент|реклама|рекламодатель)\s?[:—]|erid\b)"
                   r".{0,200}", re.I)
# в начале страницы ПРАЙМ стоят анонс с датой и теги, сама статья начинается с города и даты
HEADER = re.compile(r"\A.{0,700}?(?=^[А-ЯЁ][А-ЯЁ() ,/-]+, \d{1,2} [а-я]{3}[а-я]* ?[-–—] ?ПРАЙМ)", re.S | re.M)
FAILED = re.compile(r"(Warning|Fatal error|Parse error|Notice|Deprecated):\s.+? on line \d+", re.S)
USER_AGENT = "Mozilla/5.0 (compatible; news-ranking research; one request per article)"


def pending(conn, since: str = "") -> list[dict]:
    """Новости, у которых нет текста из ленты и страница еще не скачивалась. Если не было сети или сайт был перегружен,
    страница скачивается еще раз, но не раньше чем через час. `since` – с какого момента новость собрана, а не когда она
    вышла: «Аграрный бизнес» после четырех дней молчания отдал все новости сразу, и они остались бы без текста."""
    skip = sorted(ENGLISH | NO_PAGE)
    hour_ago = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat(timespec="seconds")
    rows = conn.execute(
        f"SELECT i.id, i.source_id, i.url, i.title FROM news_items i LEFT JOIN bodies b ON b.item_id = i.id "
        f"WHERE (b.item_id IS NULL OR (b.status IN (0, 429) OR b.status >= 500) AND b.fetched_at < ?) "
        f"AND i.body = '' AND i.url != '' AND i.url NOT LIKE '%rbc.ru/photoslider/%' "
        f"AND i.source_id NOT IN ({', '.join('?' * len(skip))}) "
        f"AND i.fetched_at >= ? ORDER BY COALESCE(i.published_at, i.fetched_at)",
        (hour_ago, *skip, since)).fetchall()
    return [dict(row) for row in rows]


def repeated(conn, source_id: str) -> set[str]:
    """Служебные строки издания, см. `REPEATED`. Найденные запоминаются: в сохраненных текстах их уже нет, и без списка
    строка возвращалась бы, как только сменятся последние статьи. Таблица создается здесь, а не миграцией: копии базы
    для эксперимента открываются только на чтение."""
    conn.execute("CREATE TABLE IF NOT EXISTS service_lines (source_id TEXT, line TEXT, PRIMARY KEY (source_id, line))")
    rows = conn.execute("SELECT b.text FROM bodies b JOIN news_items i ON i.id = b.item_id WHERE i.source_id = ? AND "
                        "b.text != '' ORDER BY b.fetched_at DESC LIMIT ?", (source_id, RECENT))
    counts = Counter(line for (text,) in rows for line in set(text.split("\n")))
    with conn:
        conn.executemany("INSERT OR IGNORE INTO service_lines VALUES (?, ?)",
                         [(source_id, line) for line, count in counts.items()
                          if count >= (REPEATED if len(line) >= LINE else OFTEN)])
    return {line for (line,) in conn.execute("SELECT line FROM service_lines WHERE source_id = ?", (source_id,))}


def without(text: str, lines: set[str]) -> str:
    """Текст без служебных строк. Если кроме них ничего нет, он остается как есть."""
    return "\n".join(line for line in text.split("\n") if line not in lines) or text


def extract(html: str, title: str = "") -> str:
    """Текст статьи без меню, рекламы и служебных строк. Заголовок в начале текста убирается: он уже есть в записи."""
    # повторы trafilatura ищет по общему кэшу всего процесса: после двух страниц с тем же абзацем третья теряет его.
    # Тогда текст статьи зависит от того, какие страницы скачивались раньше. Кэш сбрасывается, повторы ищутся только
    # внутри страницы
    LRU_TEST.clear()
    text = (trafilatura.extract(html, include_comments=False, include_tables=False, deduplicate=True,
                                prune_xpath=TEASERS) or "").translate(UNSEEN)
    lines = [line for line in map(str.strip, HEADER.sub("", text).splitlines())
             if line and not NOT_TEXT.fullmatch(line) and not ASIDE.fullmatch(line)]
    while lines and _same_heading(lines[0], title):
        lines.pop(0)
    return "" if lines and lines[0].startswith(PAYWALL) else "\n".join(lines)


def _same_heading(line: str, title: str) -> bool:
    """Строка – заголовок той же новости: у издания он бывает короче или длиннее, чем в ленте."""
    line, title = line.lower().strip(" ."), title.lower().strip(" .")
    return bool(line and title) and (line in title or (title in line and len(line) < len(title) + 40))


def download(http: httpx.Client, url: str) -> tuple[int, str]:
    """Код ответа и страница. При ошибке сети и при испорченном адресе – код 0."""
    try:
        response = http.get(url)
        return response.status_code, response.text if response.status_code == 200 else ""
    except (httpx.HTTPError, httpx.InvalidURL, ValueError):
        return 0, ""


def _read(status: int, html: str, title: str, lines: set[str]) -> tuple[int, str]:
    """Код и текст скачанной страницы без служебных строк `lines`. С кодом 500 страница потом скачается еще раз. Кэш
    trafilatura общий, поэтому страницы разбираются по одной."""
    try:
        text = without(extract(html, title), lines) if html else ""
    except Exception:                                     # noqa: BLE001 – иначе все сборы падали бы на этой странице
        return 500, ""
    if FAILED.match(text):                                # сервер сообщил об ошибке с кодом 200
        return 500, ""
    return status, "" if _same_heading(text, title) else text        # у видео кроме заголовка ничего нет


def fetch_bodies(conn, http: httpx.Client, since: str = "", pause: float = PAUSE_SECONDS, log=print) -> dict:
    """Скачивает страницы новых новостей, разные сайты одновременно, с каждого по одной. Неудачная попытка тоже
    записывается, см. `pending`."""
    by_site = {}
    for item in pending(conn, since):
        site = item["url"].partition("//")[2].partition("/")[0]
        if site not in SLOW or site not in by_site:
            by_site.setdefault(site, []).append(item)
    service = {source: repeated(conn, source) for source in {item["source_id"] for items in by_site.values()
                                                             for item in items}}
    done = found = 0
    with ThreadPoolExecutor(max(len(by_site), 1)) as pool:
        for batch in zip_longest(*by_site.values()):
            batch = [item for item in batch if item]
            pages = list(pool.map(lambda item: download(http, item["url"]), batch))
            for item, (status, html) in zip(batch, pages):
                status, text = _read(status, html, item["title"], service[item["source_id"]])
                with conn:
                    # ту же страницу мог уже записать другой процесс (сборщик и ручной запуск): текст не затирается
                    conn.execute("INSERT INTO bodies VALUES (?, ?, ?, ?) ON CONFLICT(item_id) DO UPDATE SET "
                                 "status = excluded.status, text = excluded.text, fetched_at = excluded.fetched_at "
                                 "WHERE bodies.text = ''", (item["id"], status, text, utc_now()))
                done, found = done + 1, found + bool(text)
                if done % 200 == 0:
                    log(f"страниц {done}, с текстом {found}")
            time.sleep(pause)
    return {"with_text": found, "without_text": done - found}


def apply(conn, items: list[dict]) -> list[dict]:
    """Подставляет начало статьи в `body`, если ленты дали только анонс. Сначала своя страница, потом страница
    другой записи той же группы повторов."""
    need = [item for item in items if not item.get("body") and item.get("source_id") not in ENGLISH]
    own, by_group = {}, {}
    for start in range(0, len(need), 500):
        chunk = [item["id"] for item in need[start:start + 500]]
        own.update(conn.execute(f"SELECT item_id, text FROM bodies WHERE text != '' AND item_id IN "
                                f"({', '.join('?' * len(chunk))})", chunk).fetchall())
    groups = [item["group_id"] for item in need if item.get("group_id") and item["id"] not in own]
    for start in range(0, len(groups), 500):
        chunk = groups[start:start + 500]                 # самый длинный текст группы записывается последним
        by_group.update(conn.execute(
            f"SELECT i.group_id, b.text FROM bodies b JOIN news_items i ON i.id = b.item_id WHERE b.text != '' AND "
            f"i.group_id IN ({', '.join('?' * len(chunk))}) ORDER BY LENGTH(b.text)", chunk).fetchall())
    need_ids = {item["id"] for item in need}
    result = []
    for item in items:
        text = own.get(item["id"]) or by_group.get(item.get("group_id") or "")
        # `full` читает только языковая модель, остальным методам хватает начала статьи
        result.append({**item, "body": text[:LEAD_CHARS], "full": text} if text and item["id"] in need_ids else item)
    return result


def _encoding(page: bytes) -> str:
    """Кодировка из самой страницы, если сервер ее не назвал: спортивный сайт Интерфакса отдает windows-1251."""
    found = re.search(rb"charset=[\"']?(windows-1251|koi8-r)", page[:3000], re.I)
    return found[1].decode() if found else "utf-8"


def client() -> httpx.Client:
    return httpx.Client(timeout=15, follow_redirects=True, headers={"User-Agent": USER_AGENT},
                        default_encoding=_encoding)


def fetch_recent(conn, hours: int = 24) -> dict:
    """Страницы новостей, собранных за последние сутки: так сборщик по расписанию сразу дает ленте полный текст."""
    since = (datetime.now(timezone.utc) - timedelta(hours=hours)).isoformat(timespec="seconds")
    with client() as http:
        return fetch_bodies(conn, http, since, log=lambda *_: None)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Полный текст новостей со страниц изданий")
    parser.add_argument("--since", default="", help="дата, с которой скачивать, например 2026-12-15")
    args = parser.parse_args(argv)
    with client() as http:
        print(fetch_bodies(connect(), http, args.since))


if __name__ == "__main__":
    main()
