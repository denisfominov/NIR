"""Работа модели над лентой: проверка, касается ли новость компании, и разбор влияния.

Проверка (`backend/match/context.py`) идет до показа в любом режиме, кроме поиска, и занимает около секунды на новость.
Балл новости умножается на балл связи, посторонние страница убирает в свернутую строку под лентой. Новость, которую
пользователь отметил как полезную или среднюю, не убирается. В режиме «Разбор влияния» модель затем продумывает, что
каждая из первых новостей даст компании (`backend/match/impact.py`), это 20–40 секунд на новость.

Оба вопроса модель разбирает в фоне, страница показывает готовое и прогресс. Ответы лежат в общем кэше, поэтому пара
«компания – новость» читается один раз.
"""

import time
from contextlib import closing

from backend.llm.client import make_client
from backend.match import ask, context, impact
from backend.news import fulltext, translate
from backend.news.store import connect
from backend.service import jobs

ASK = {"check": context.ask, "impact": impact.assess}
AGAIN = 600                # секунд, через которые новости без ответа модели читаются еще раз
LEFT = 5                   # секунд: открытая страница спрашивает о ленте чаще
JUST = 10                  # ответы законченного чтения могли не попасть в уже собранную ленту


def load(conn, ids: list[str]) -> list[dict]:
    """Новости с началом статьи и переводом, такими же их получают методы ранжирования."""
    rows = {row["id"]: dict(row) for row in conn.execute(
        f"SELECT * FROM news_items WHERE id IN ({', '.join('?' * len(ids))})", ids)}
    return translate.apply(conn, fulltext.apply(conn, [rows[news_id] for news_id in ids if news_id in rows]))


def _ready(known, conn, company, ids: list[str]) -> dict:
    client = make_client()
    found = {item["id"]: known(client, company, item) for item in load(conn, ids)}
    return {news_id: answer for news_id, answer in found.items() if answer is not None}


def scores(conn, company, ids: list[str]) -> dict[str, float]:
    """{новость: балл связи от 0 до 3} по готовым ответам. Непрочитанных новостей в словаре нет."""
    return _ready(context.known, conn, company, ids)


def impacts(conn, company, ids: list[str]) -> dict[str, dict]:
    """{новость: разбор влияния} по готовым ответам."""
    return _ready(impact.known, conn, company, ids)


def client_for(job, heard=None):
    """Клиент, который не дописывает ответ, если его страницу закрыли, а другая ждет очереди. Разбор новости длится до
    полуминуты, и столько же ждала бы новая страница. Пока страница открыта, ответ дописывается: иначе две вкладки
    прерывали бы друг друга без конца."""
    def tick():
        if not jobs.QUEUE.empty() and time.monotonic() - job.polled > LEFT:
            raise jobs.Cancelled
    return make_client(tick=tick, heard=heard)


def read(question: str, company, ids: list[str], job) -> None:
    """Модель отвечает на вопрос о каждой новости. Когда пользователь запускает другой расчет, чтение уступает ему,
    страница потом запустит его снова."""
    with closing(connect()) as conn:
        news = load(conn, ids)

    def step(total):
        job.total = total
        job.step()
        if not jobs.QUEUE.empty():
            raise jobs.Cancelled

    context.read(client_for(job), company, news, step, ASK[question])


def start(question: str, company, first: list[str], unread: list[str]) -> bool:
    """Ставит чтение в очередь. Возвращает True, пока странице стоит спрашивать ленту еще раз. Порядок новостей в ключ
    не входит: близкие баллы со временем могут поменяться местами, и чтение началось бы заново."""
    key = (question, company.id, hash(company.model_dump_json()), *sorted(first))
    job = jobs.poll(key, lambda job: read(question, company, unread, job), max_age=AGAIN, wait=0)
    return not job.error and (job.finished is None or time.monotonic() - job.finished < JUST)


def answer(company, question: str, ids: list[str]) -> dict:
    """Ответ на вопрос по новостям `ids`. Модель пишет его в фоне, до конца расчета `running`. Каждое законченное
    утверждение проверяется и отдается сразу: весь ответ занимает до полуминуты."""
    def work(job):
        job.label = "Составляю ответ"
        with closing(connect()) as conn:
            news = load(conn, ids)
        ended = 0

        def heard(text):
            nonlocal ended
            if (now := text.count("}")) > ended:
                ended, found = now, ask.checked(ask.written(text), question, news)
                if found["points"]:                      # скобка внутри цитаты: показанное раньше остается
                    job.partial = found
        return ask.answer(client_for(job, heard), company, question, news)
    job = jobs.poll(("ask", company.id, hash(company.model_dump_json()), question, *ids), work, wait=0)
    if job.error:
        return {"running": False, "error": job.error}
    return {"running": job.finished is None, **(job.result or job.partial or {})}
