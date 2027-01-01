"""Чтение новостей заранее, чтобы ленту можно было показать сразу и уже без посторонних новостей.

После каждого сбора сервис считает векторы новых новостей для поиска по смыслу. Затем модель проверяет новые новости
компаний, чьи ленты недавно открывали, и разбирает влияние первых из них, а потом проверяет новости остальных компаний.
Ответы ложатся в кэш по паре «компания – новость», сама лента строится по нему, когда ее откроют. Первая проверка всех
24 компаний занимает около получаса, потом за час в первую сотню компании попадает около восьми новых новостей, это
меньше десяти секунд работы модели. Расчеты пользователя идут первыми: чтение ждет, пока очередь
(`backend/service/jobs.py`) не освободится, а недописанный ответ обрывает и потом читает новость снова. С настройкой
READ_AHEAD=false модель читает, только когда ленту открывают, заранее считаются одни векторы.
"""

import logging
import time
from contextlib import closing
from datetime import datetime, timedelta, timezone

from backend.company import store
from backend.config import get_settings
from backend.llm import turn
from backend.llm.client import make_client
from backend.match import context, impact
from backend.news.store import connect
from backend.news.window import load_window
from backend.service import check, feed, feedback, jobs, meaning

PAUSE = 30                 # секунд между проверками, не появились ли новости
DAYS, MOST = 7, 5          # чьи ленты разбирать: открытые за последнюю неделю, не больше пяти компаний
HOURS = 168                # период ленты, которую не открывали: на странице по умолчанию неделя


def opened(company_id: str, hours: int) -> None:
    """Запоминает, что ленту компании открыли, и ее период."""
    with closing(feedback.connect()) as conn, conn:
        conn.execute("INSERT OR REPLACE INTO opened VALUES (?, ?, ?)",
                     (company_id, hours, datetime.now(timezone.utc).isoformat(timespec="seconds")))


def recent() -> list[tuple]:
    """Компании и периоды недавно открытых лент, последние сверху."""
    since, companies = (datetime.now(timezone.utc) - timedelta(days=DAYS)).isoformat(), store.profiles()
    with closing(feedback.connect()) as conn:
        rows = conn.execute("SELECT company_id, hours FROM opened WHERE at >= ? ORDER BY at DESC", (since,)).fetchall()
    return [(companies[row["company_id"]], row["hours"]) for row in rows if row["company_id"] in companies][:MOST]


def period(company_id: str) -> int:
    """За сколько часов модель заранее читает новости компании: период, с которым ее ленту открывали, или обычный."""
    return next((hours for company, hours in recent() if company.id == company_id), HOURS)


def wanted() -> bool:
    """Модель нужна пользователю: ждет или идет расчет, собирается черновик профиля."""
    return jobs.busy() or turn.busy()


def give_way(*_) -> None:
    while wanted():
        time.sleep(1)


def stop() -> None:
    if wanted():
        raise jobs.Cancelled


def read(client, company, news: list, ask=context.ask) -> None:
    """Чтение новостей, пока моделью не пользуются. После обрыва ответы на прочитанные новости берутся из кэша."""
    while True:
        give_way()
        try:
            context.read(client, company, news, give_way, ask)
            return
        except jobs.Cancelled:
            continue


def others(opened: list[tuple]) -> list[tuple]:
    """Остальные компании сервиса с обычным периодом ленты."""
    first = {company.id for company, _ in opened}
    return [(company, HOURS) for company in store.profiles().values() if company.id not in first]


def check_feed(company, hours: int, client) -> int:
    """Модель проверяет новости ленты «на сейчас». Уже проверенные берутся из кэша."""
    unread = feed.page(feed.build(company, "profile", datetime.now(timezone.utc), hours), company.id, 1, taught=True,
                       depth=context.DEPTH)["unread"]
    with closing(connect()) as conn:
        news = check.load(conn, unread)
    read(client, company, news)
    return len(news)


def study_feed(company, hours: int, client) -> int:
    """Модель разбирает влияние первых новостей проверенной ленты."""
    shown = feed.page(feed.build(company, "profile", datetime.now(timezone.utc), hours), company.id, feed.LONGEST,
                      taught=True, depth=context.DEPTH)["news"]
    with closing(connect()) as conn:
        chosen = feed.visible(shown, impact.AHEAD)
        ready = check.impacts(conn, company, chosen)
        news = check.load(conn, [news_id for news_id in chosen if news_id not in ready])
    read(client, company, news, impact.assess)
    return len(news)


def index() -> int:
    """Векторы новостей за самый длинный период недавно открытых лент: без них новость нельзя найти по смыслу."""
    now, hours = datetime.now(timezone.utc), max([HOURS, *(hours for _, hours in recent())])
    with closing(connect()) as conn:
        items = load_window(conn, now - timedelta(hours=hours), now)
    return meaning.prepare(items, give_way)


def last_collected() -> str:
    with closing(connect()) as conn:
        return conn.execute("SELECT MAX(finished_at) FROM collect_runs WHERE sources_ok > 0").fetchone()[0] or ""


def read_all(client, last: str) -> bool:
    """Все ленты по очереди. False – тем временем прошел новый сбор, и снова начинать надо с недавно открытых."""
    index()
    if not get_settings().read_ahead:
        return True
    opened = recent()
    for company, hours in opened:
        check_feed(company, hours, client)
    for company, hours in opened:
        study_feed(company, hours, client)
    for company, hours in others(opened):
        if last_collected() != last:
            return False
        check_feed(company, hours, client)
    return True


def follow() -> None:
    """Поток сервиса. После ошибки, например если модель недоступна, те же новости читаются при следующей проверке."""
    if get_settings().llm_backend == "off":
        return
    client, seen, failed = make_client(tick=stop), "", ""
    while True:
        try:
            last = last_collected()
            if last != seen and read_all(client, last):
                seen = last
            failed = ""
        except Exception as error:                        # noqa: BLE001 – поток не должен остановиться
            if str(error) != failed:                      # одну и ту же ошибку раз в полминуты писать незачем
                logging.getLogger("uvicorn.error").warning("чтение заранее прервано: %s", error)
            failed = str(error)
        time.sleep(PAUSE)
