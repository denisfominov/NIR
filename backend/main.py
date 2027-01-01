"""API сервиса: лента и поиск, разбор влияния, отметки пользователя, дайджест. Профили компаний – в
`backend/service/companies.py`.

Лента (`backend/service/feed.py`) строится методом M3 по профилю, и языковая модель проверяет, касаются ли найденные
новости компании. С `method=impact` порядок тот же, а первые новости модель еще и разбирает: на чем компания заработает
и на чем потеряет. С `method=learned` порядок считает M5, это идет в фоне: ответ 202 с прогрессом, страница повторяет
запрос, пока лента не готова. Параметр `at` строит ленту на прошлую дату (время UTC):
`/feed.html?company=lenta&at=2026-12-18T00:00` – новости «Ленты» на конец dev.
"""

import json
import re
import threading
import time
from contextlib import asynccontextmanager, closing
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Literal

import httpx
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.company import store
from backend.config import get_settings
from backend.llm import turn
from backend.llm.client import MODEL_OFF, LLMUnavailable, make_client
from backend.match import context, impact
from backend.news import fulltext, quality, silence, translate
from backend.news.sources import SOURCES, TITLES
from backend.news.store import connect, members
from backend.service import (
    ahead,
    check,
    companies,
    digest,
    feed,
    feedback,
    icons,
    jobs,
    reasons,
    shown,
    training,
    whereabouts,
)
from backend.service.companies import company_or_404

PAGES = Path(__file__).parent / "service" / "page"
LONGEST = 24 * 90           # часов: самый длинный период ленты, три месяца
DENSE = 100                 # записей за день: если их меньше, сборщик в этот день не работал
FRESH = 600                # секунд: лента «на сейчас» в M5 считается заново не чаще, чем собираются новости
KEEP, MOST = 30, 8         # сколько секунд хранить собранную ленту и сколько лент
KEPT: dict[tuple, tuple[float, dict]] = {}


def _warm_up() -> None:
    """Строит ленты одной компании, чтобы новости уже были разобраны на слова. Иначе первый пользователь после запуска
    сервера ждал бы ленту за месяц больше двадцати секунд."""
    company = next(iter(store.profiles().values()), None)
    if company is not None:
        for hours in (ahead.HOURS, LONGEST):
            feed.build(company, "profile", _moment(None), hours)


@asynccontextmanager
async def _lifespan(_):
    threading.Thread(target=_warm_up, daemon=True).start()
    threading.Thread(target=ahead.follow, daemon=True).start()
    yield


app = FastAPI(title="News Ranking", version="0.2.0", lifespan=_lifespan)
app.include_router(companies.router)


def _moment(at: datetime | None) -> datetime:
    """Момент ленты в UTC, по умолчанию текущий."""
    if at is None:
        return datetime.now(timezone.utc)
    if not 2000 <= at.year <= 2100:                   # у крайних дат нет соседних: вычесть из них период нельзя
        raise HTTPException(422, "дата должна быть между 2000 и 2100 годом")
    return at.astimezone(timezone.utc) if at.tzinfo else at.replace(tzinfo=timezone.utc)


def _collected(company, hours: int, at: datetime | None = None, query: str = "", keep: float | None = None) -> dict:
    """Лента по профилю или поиск, собранные не раньше чем полминуты (`keep` секунд) назад. Пока модель читает
    новости, страница спрашивает о ленте каждые 1,5–3 с, а меняются за это время только ответы модели и отметки, их
    добавляет `feed.page`. После сбора новостей и правки профиля лента собирается сразу."""
    key = (company.id, hash(company.model_dump_json()), hours, at, query, ahead.last_collected())
    made, found = KEPT.get(key, (0.0, None))
    if found is None or time.monotonic() - made > (KEEP if keep is None else keep):
        found = feed.build(company, "profile", _moment(at), hours, query)
        if len(KEPT) >= MOST:
            KEPT.clear()
        KEPT[key] = time.monotonic(), found
    return found


def _model_available() -> bool:
    """Сервер отвечает, и модель из настроек на нем есть."""
    settings = get_settings()
    if settings.llm_backend == "off":
        return False
    try:
        key = {"Authorization": f"Bearer {settings.llm_api_key}"} if settings.llm_api_key else {}
        response = httpx.get(settings.llm_base_url.rstrip("/") + "/models", timeout=1, headers=key)
        names = {model["id"] for model in response.raise_for_status().json().get("data") or []}
    except (httpx.HTTPError, ValueError):
        return False
    return bool({settings.llm_model, f"{settings.llm_model}:latest"} & names)


def _dense_from(conn) -> str:
    """Первый день, с которого новости собираются подряд. За более ранние дни в базе есть только отдельные записи."""
    start = (datetime.now(timezone.utc) - timedelta(hours=LONGEST)).date().isoformat()
    counts = dict(conn.execute("SELECT substr(COALESCE(published_at, fetched_at), 1, 10) AS day, COUNT(*) "
                               "FROM news_items WHERE COALESCE(published_at, fetched_at) >= ? GROUP BY day", (start,)))
    day = max(counts, default="")
    while day and counts.get(before := (date.fromisoformat(day) - timedelta(days=1)).isoformat(), 0) >= DENSE:
        day = before
    return day


@app.get("/api/health")
def health():
    """Состояние сервиса: когда последний раз собирались новости, сколько их за сутки, доступна ли языковая модель и
    занята ли она лентами пользователя, сколько отметок поставлено и сколько из них M5 еще не учла (`untaught`),
    с какого дня новости собраны подряд (`dense_from`), какие источники замолчали (`silent`)."""
    with closing(connect()) as conn:
        last = conn.execute("SELECT MAX(finished_at) FROM collect_runs WHERE sources_ok > 0").fetchone()[0]
        day = (datetime.now(timezone.utc) - timedelta(days=1)).isoformat()
        fresh = conn.execute("SELECT COUNT(DISTINCT COALESCE(group_id, id)) FROM news_items "
                             "WHERE COALESCE(published_at, fetched_at) >= ?", (day,)).fetchone()[0]
        dense = _dense_from(conn)
        quiet = [TITLES[source] for source in silence.silent(conn, datetime.now(timezone.utc)) if source in TITLES]
    with closing(feedback.connect()) as saved:
        marks = feedback.marks(saved)
    return {"status": "ok", "last_collected": last, "news_last_day": fresh, "dense_from": dense,
            "model": _model_available(), "busy": jobs.busy(), "marks": len(marks), "untaught": training.untaught(marks),
            "silent": sorted(quiet)}


@app.get("/api/sources")
def sources():
    """Откуда берутся новости: сколько новых записей дала каждая лента за сутки, когда вышла последняя, ответила ли
    лента при последнем сборе, за какие часы последних суток новости могли пропасть (`gaps`) и молчит ли она дольше
    обычного (`silent` – сколько рабочих часов и какой перерыв для нее обычный). Издания изредка ставят новости время
    из будущего, тогда берется время сбора. `strange` – что не так с самими новостями издания."""
    day = (datetime.now(timezone.utc) - timedelta(days=1)).isoformat()
    with closing(connect()) as conn:
        found = {row[0]: row[1:] for row in conn.execute(
            "SELECT source_id, MAX(MIN(COALESCE(published_at, fetched_at), fetched_at)), "
            "SUM(COALESCE(published_at, fetched_at) >= ?) FROM news_items GROUP BY source_id", (day,))}
        run = conn.execute("SELECT errors FROM collect_runs WHERE sources_ok > 0 ORDER BY id DESC LIMIT 1").fetchone()
        gaps = [json.loads(row[0]) for row in conn.execute(
            "SELECT gaps FROM collect_runs WHERE started_at >= ? AND gaps != '{}' ORDER BY id", (day,))]
        quiet, strange = (check(conn, datetime.now(timezone.utc)) for check in (silence.silent, quality.strange))
    failed = json.loads(run["errors"]) if run else {}
    rows = [{"name": TITLES[source["id"]], "last": found.get(source["id"], ("", 0))[0],
             "day": found.get(source["id"], ("", 0))[1], "error": failed.get(source["id"], ""),
             "gaps": [gap[source["id"]] for gap in gaps if source["id"] in gap], "silent": quiet.get(source["id"]),
             "strange": strange.get(source["id"], [])} for source in SOURCES]
    return sorted(rows, key=lambda row: -row["day"])


def checked_depth() -> int:
    """Сколько первых новостей ленты проверяет модель, 0 – модели нет."""
    return context.DEPTH if get_settings().llm_backend != "off" else 0


@app.get("/api/feed/{company_id}/new")
def new_in_feed(company_id: str, since: datetime):
    """Сколько новостей ленты «По профилю» попало в базу после `since` и заголовок самой важной. Новость считается,
    когда модель проверит, что она касается компании. `events` – те, о которых стоит сообщить сразу: событие дойдет до
    компании или произошло с ней самой, `last` – когда в базу попала последняя из них. Список пуст, пока модель
    проверила не все новые: иначе новость, прочитанная позже соседних, осталась бы без уведомления."""
    company, after = company_or_404(company_id), _moment(since).isoformat()
    depth = checked_depth()
    shown = feed.page(_collected(company, ahead.period(company_id)), company_id, feed.LONGEST, taught=True, depth=depth)
    new = [news for news in shown["news"] if news["saved_at"] > after
           and not news["unrelated"] and (news["context"] is not None or not depth)]
    with closing(connect()) as conn:
        waiting = any(item["saved_at"] > after for item in check.load(conn, shown["unread"]))
    events = [news for news in new if (news["context"] or 0) >= feed.EVENT and not waiting
              and not (news["under"] or news["market"])]
    return {"new": len(new), "title": new[0]["title"] if new else "", "name": company.name,
            "last": max((news["saved_at"] for news in events), default=""),
            "events": [{"id": news["id"], "title": news["title"], "reason": news["why"][0]["reason"]}
                       for news in events]}


@app.get("/api/feed/{company_id}")
def company_feed(company_id: str, method: str = "profile", hours: int = Query(ahead.HOURS, ge=1, le=LONGEST),
                 k: int = Query(20, ge=1, le=feed.LONGEST), at: datetime | None = None,
                 q: str = Query("", max_length=200), deep: bool = False):
    """Лента за `hours` часов до `at` (по умолчанию до текущего момента). С `q` – поиск по словам за тот же период,
    порядок в нем всегда по профилю. В ленте по профилю балл поправлен на отметки пользователя, M5 учитывает их при
    обучении. `checked` – сколько новостей ленты модель уже проверила на связь с компанией и идет ли проверка,
    `studied` – то же о разборе влияния. Первые пять новостей разбираются сразу, с `deep` – двадцать: десять, как только
    известны их места, следующие после проверки. `left` – сколько из двадцати еще не разобрано и не заказано."""
    company, query = company_or_404(company_id), q.strip()
    if method not in ("profile", "impact", "learned"):
        raise HTTPException(400, "method – profile, impact или learned")
    if method == "impact" and not query and get_settings().llm_backend == "off":
        raise HTTPException(503, MODEL_OFF)
    if query or method != "learned":
        found = _collected(company, hours, at, query)
    else:
        job = _learned(company, hours, at)
        if job.result is None:
            return JSONResponse({"pending": True, "done": job.done, "total": job.total, "label": job.label,
                                 "ahead": jobs.ahead(job)},
                                status_code=202)
        found = job.result
    depth = 0 if query else checked_depth()
    if depth and at is None:
        ahead.opened(company_id, hours)
    # разбор влияния долгий, поэтому ждет новых ответов, а не идет по прежним
    shown = feed.page(found, company_id, k, taught=not query and method != "learned", depth=depth,
                      recall=method != "impact")
    first, unread, earlier = shown.pop("first"), shown.pop("unread"), shown.pop("earlier")
    if query and method != "learned":
        _explain_places(company, hours, at, shown["news"])
    if query and feed.is_question(query) and get_settings().llm_backend != "off":
        shown["answer"] = _answer(company, query, shown["news"])
    if not first:
        return {**shown, "checked": None}
    studying = False
    if method == "impact":
        chosen = feed.visible([n for n in shown["news"] if n["settled"]], impact.FIRST)
        if unread:
            chosen = impact.ready_part(chosen, len(first) - len(unread))
        most = impact.FIRST if deep else impact.AHEAD
        shown["studied"] = _study(company, shown["news"], chosen, most)
        if unread:                                    # сколько новостей разбирать, до конца проверки не известно
            shown["studied"]["total"] = most
        studying = shown["studied"]["running"]
    running = bool(unread) and (studying or check.start("check", company, first, unread))
    shown["checked"] = {"done": len(first) - len(unread), "total": len(first), "running": running}
    if earlier:                                       # столько новостей стоит по ответам до правки профиля
        shown["checked"]["earlier"] = earlier
    return shown


def _learned(company, hours: int, at: datetime | None) -> jobs.Job:
    """Расчет ленты «По отметкам» в очереди. Он начинается заново после правки профиля и после обучения."""
    try:
        model = training.current_model()
    except ValueError as error:                        # в папке results нет сохраненной разметки
        raise HTTPException(503, f"Алгоритм этого режима не обучен: {error}") from None
    now, profile = _moment(at), hash(company.model_dump_json())
    job = jobs.poll(("learned", company.id, profile, hours, at and now, model.name, model.stat().st_mtime),
                    lambda job: feed.build(company, "learned", now, hours, job=job),
                    max_age=FRESH if at is None else float("inf"))
    if job.error:
        raise HTTPException(503, f"лента не построилась: {job.error}")
    return job


def _explain_places(company, hours: int, at: datetime | None, news: list[dict]) -> None:
    """Записывает в `where` каждой найденной новости ее место в ленте или причину, по которой ее там нет."""
    found = _collected(company, hours, at, keep=FRESH)
    usual = feed.page(found, company.id, feed.LONGEST, taught=True, depth=checked_depth())
    with closing(connect()) as conn:
        places = whereabouts.explain(company, check.load(conn, [entry["id"] for entry in news]), found, usual)
    for entry in news:
        entry["where"] = feed.plain(places.get(entry["id"], ""))


def _answer(company, question: str, news: list[dict]) -> dict:
    found = check.answer(company, question, [entry["id"] for entry in news])
    points = [{**point, "text": feed.plain(point["text"])} for point in found.get("points", ())]
    return {**found, "points": points, "missing": feed.plain(found.get("missing", ""))}


def _study(company, news: list[dict], first: list[str], most: int) -> dict:
    """Разбор влияния новостей `first`: готовый записывается в `impact` новости, из остальных первые `most` модель
    читает в фоне."""
    with closing(connect()) as conn:
        ready = check.impacts(conn, company, first)
    for entry in news:
        if entry["id"] in ready:
            entry["impact"] = _plain(ready[entry["id"]])
    wanted, left = first[:most], [news_id for news_id in first[most:] if news_id not in ready]
    unread = [news_id for news_id in wanted if news_id not in ready]
    return {"done": len(wanted) - len(unread), "total": len(wanted), "waiting": unread, "left": len(left),
            "running": bool(unread) and check.start("impact", company, wanted, unread)}


def _plain(found: dict) -> dict:
    """Разбор с «е» вместо «ё», цитаты остаются как в новости. На странице перед `check` стоит «Проверить:», повтор
    этого слова в начале ответа убирается."""
    found = found | {"check": re.sub(r"^проверить[,:]?\s+", "", found.get("check") or "", flags=re.I)}
    sides = {side: {name: text if name == "quote" else feed.plain(text) for name, text in found[side].items()}
             for side in impact.SIDES if found[side]}
    sides["do"] = [step | {"what": feed.plain(step["what"])} for step in found["do"]]
    return {name: feed.plain(value) if isinstance(value, str) else value for name, value in found.items()} | sides


@app.get("/api/impact/{company_id}/{news_id}")
@turn.taken()
def news_impact(company_id: str, news_id: str):
    """Разбор влияния одной новости по запросу, ответ кэшируется."""
    company = company_or_404(company_id)
    with closing(connect()) as conn:
        row = conn.execute("SELECT * FROM news_items WHERE id = ?", (news_id,)).fetchone()
        if row is None:
            raise HTTPException(404, "нет такой новости")
        item = translate.apply(conn, fulltext.apply(conn, [dict(row)]))[0]
    try:
        return _plain(impact.assess(make_client(), company, item))
    except LLMUnavailable as error:
        raise HTTPException(503, str(error)) from error


class Mark(BaseModel):
    company_id: str
    news_id: str
    grade: Literal["useful", "medium", "useless", ""]
    facts: list[str] = Field([], max_length=100)
    at: datetime | None = None
    hours: int = Field(ahead.HOURS, ge=1, le=LONGEST)
    reason: Literal["sense", "general", "market", "known", ""] = ""


@app.post("/api/feedback")
def save_mark(body: Mark):
    """Отметка «полезно», «средне» или «неважно», пустая строка снимает ее. `facts` – факты профиля, по которым новость
    попала в ленту, `at` и `hours` – сама лента, `reason` – почему новость неважна. В ответе – веса фактов с учетом
    новой отметки."""
    company_or_404(body.company_id)
    with closing(connect()) as conn:
        same = members(conn, body.news_id)
    if not same:
        raise HTTPException(404, "нет такой новости")
    with closing(feedback.connect()) as saved:
        feedback.save(saved, body.company_id, body.news_id, body.grade, body.facts, _moment(body.at), body.hours, same,
                      body.reason)
        return {"weights": feedback.fact_weights(saved, body.company_id)}


@app.get("/api/feedback/{company_id}")
def explain_marks(company_id: str):
    """Разбор отметок компании: почему новость получила оценку и какие новости приводит каждый факт профиля."""
    company = company_or_404(company_id)
    with closing(connect()) as conn, closing(feedback.connect()) as saved:
        found = reasons.analyse(company, conn, saved)
    marks = [{**mark, "title": feed.plain(mark["title"]), "why": feed.plain(mark["why"])} for mark in found["marks"]]
    return {"marks": marks, "facts": found["facts"], "reasons": reasons.REASONS}


@app.delete("/api/feedback/{company_id}")
def clear_marks(company_id: str):
    with closing(feedback.connect()) as saved:
        feedback.clear(saved, company_id)
    return {"weights": {}}


class ShownNews(BaseModel):
    id: str
    action: Literal["seen", "opened"]
    place: int
    score: float
    context: float | None


class Shown(BaseModel):
    company_id: str
    method: Literal["profile", "impact", "learned"]
    at: datetime
    hours: int
    news: list[ShownNews] = Field(max_length=500)


@app.post("/api/shown", status_code=204)
def save_shown(body: Shown):
    """Какие новости ленты были на экране и какие открыли. На порядок не влияет, см. backend/service/shown.py."""
    company_or_404(body.company_id)
    with closing(feedback.connect()) as saved:
        shown.save(saved, body.company_id, body.method, body.at, body.hours, [news.model_dump() for news in body.news])


@app.get("/api/train")
def training_status():
    return training.STATE


@app.post("/api/train", status_code=202)
def train_on_marks():
    """Дообучает M5 сервиса на разметке dev и отметках пользователя. До полуминуты: признаки отметок считаются по
    их лентам. После обучения режим «learned» берет новую модель."""
    with closing(feedback.connect()) as saved:
        marks = len(feedback.marks(saved))
    if not marks:                                     # отметки сняты: лента возвращается к модели эксперимента
        training.model_path().unlink(missing_ok=True)
        raise HTTPException(400, "Отметок пока нет. Отметьте несколько новостей кнопками «полезно», «средне», "
                                 "«неважно» и повторите.")
    return training.start(marks)


@app.post("/api/digest.docx")
def digest_docx(body: digest.Digest):
    """Дайджест в Word из новостей, которые пользователь видит в ленте."""
    return Response(digest.to_docx(body), headers={"Content-Disposition": 'attachment; filename="digest.docx"'},
                    media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document")


class Pages(StaticFiles):
    """Страницы сервиса. Браузер каждый раз спрашивает, не изменился ли файл, иначе после обновления остался бы старый
    скрипт."""

    def file_response(self, *args, **kwargs):
        response = super().file_response(*args, **kwargs)
        response.headers["Cache-Control"] = "no-cache"
        return response


icons.add_routes(app)
app.mount("/", Pages(directory=PAGES, html=True))
