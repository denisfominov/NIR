"""API сервиса: список компаний и лента новостей для выбранной компании с объяснением, почему новость в ленте.

Лента строится методом M3 по профилю, с `method=links` – методом M4 на языковой модели, с `method=learned` – M5. В
ленте M4 берет кандидатов из первых 10 новостей M3 и BM25, а не 30, как в эксперименте. Даже так первый расчет на
локальной модели идет полторы-две минуты, поэтому M4 считается в фоновом потоке: ответ 202 с прогрессом, страница
повторяет запрос, пока лента не готова. Повторные расчеты берут ответы модели из кэша. Параметр `at` строит ленту на
прошлую дату: `/?at=2026-12-18T00:00` показывает ленту на конец dev.

Порядок ленты – по баллу метода (свежесть в нем один из множителей), `level` – самая прямая связь новости с
компанией. Профиль компании отдается, чтобы пользователь видел, по каким фактам идет поиск. Что новость значит для
компании (риск или возможность), модель пишет только по запросу для одной новости: `/api/impact/...`.
"""

import pickle
import threading
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse, JSONResponse, Response
from pydantic import BaseModel, Field

from backend import digest, factors, feedback, icons, vocabulary
from backend.company.load import load_profiles
from backend.config import REPO_ROOT, get_settings
from backend.eval import dense, learned, run
from backend.eval.slice import load_slice
from backend.llm.client import LLMUnavailable, OffClient, make_client
from backend.match import impact
from backend.match.links import GROUPS, LinkRanker, profile_facts
from backend.match.score import rank
from backend.news import fulltext, translate
from backend.news.sources import SOURCES, TITLES, safe_url
from backend.news.store import connect

PAGE = Path(__file__).with_name("feed_page.html")
RESULTS = REPO_ROOT / "results"
OUTLETS = {source["name"]: TITLES.get(source["id"], source["name"]) for source in SOURCES}
LINKS_FRESH_MINUTES = 10   # лента M4 «на сейчас» пересчитывается не чаще: новости собираются раз в 10 минут

app = FastAPI(title="News Ranking", version="0.2.0")


def _company(company_id: str):
    companies = load_profiles()
    if company_id not in companies:
        raise HTTPException(404, "нет такой компании")
    return companies[company_id]


def _e(text: str) -> str:
    """«е» вместо «ё» в тексте страницы. Словарь и профили не меняются: их текст входит в промпт M4 и ключ кэша."""
    return text.replace("ё", "е").replace("Ё", "Е")


def _lower(label: str) -> str:
    """Строчная первая буква, аббревиатуры («IT и связь», «ЖКХ») остаются как есть."""
    return label if label[:2].isupper() else label[:1].lower() + label[1:]


def _reason(evidence) -> str:
    """Признак M3 человеческими словами."""
    if evidence.kind == "name":
        return "названа компания"
    if evidence.kind == "term":
        return evidence.key.removeprefix("term:")
    if evidence.kind == "topic":
        return "тема: " + _lower(vocabulary.load()["topics"][evidence.key]["name"])
    if evidence.kind == "industry":
        return "отрасль: " + _lower(factors.industry_label(evidence.key.removeprefix("industry:")))
    kind, place = evidence.key.split(":", 1)
    return "география: " + (place if kind == "region" else place.title())    # «Мурманская область», «Южная Корея»


def _places(company) -> list[str]:
    return list(dict.fromkeys([company.region, *company.operating_regions,
                               *(country.title() for country in company.countries)]))


# Ключ факта профиля, общий для M3 и M4: по нему страница считает, сколько новостей ленты дал каждый факт профиля,
# и фильтрует ленту по факту. У M3 факт – признак (`term:<факт>`, ключ темы, `region:`/`country:`), у M4 – номер
# факта в промпте (`p1`, `t2`, `g1`).
def _fact_key(evidence) -> str:
    if evidence.kind in ("name", "industry"):
        return evidence.kind
    if evidence.kind == "topic":
        return f"topic:{evidence.key}"
    if evidence.kind == "geo":
        return "geo:" + evidence.key.split(":", 1)[1].lower()
    return evidence.key


def _link_keys(company) -> dict[str, str]:
    keys = {"n1": "name", "o1": "industry"}
    for group, (prefix, _) in GROUPS.items():
        keys.update({f"{prefix}{n}": f"term:{fact.value}" for n, fact in enumerate(getattr(company, group), 1)})
    keys.update({f"t{n}": f"topic:{topic.key}" for n, topic in enumerate(company.topics, 1)})
    keys.update({f"g{n}": f"geo:{place.lower()}" for n, place in enumerate(_places(company), 1)})
    return keys


# уровень связи по самому прямому признаку: компания названа, затронуты ее продукты и рынки или только отрасль и темы
LEVELS = {"name": "company", "term": "business"}


def _level(kinds) -> str:
    if not kinds:
        return "other"                                     # M5 может поднять новость без признаков профиля
    return next((LEVELS[kind] for kind in LEVELS if kind in kinds), "industry")


def _news(item, score: float, why: list[dict], kinds) -> dict:
    return {"id": item["id"], "title": item["title"], "url": safe_url(item["url"]), "level": _level(set(kinds)),
            "summary": item.get("summary", "")[:300],
            "source": TITLES.get(item.get("source_id", ""), item["source"]),
            "published_at": item["published_at"], "sources": item.get("group_size", 1),
            "outlets": [OUTLETS.get(name, name) for name in item.get("sources", [])], "score": round(score, 2),
            "why": [{**reason, "reason": _e(reason["reason"])} for reason in why]}


@app.get("/", response_class=HTMLResponse)
def page():
    return PAGE.read_text(encoding="utf-8")


icons.add_routes(app)


@app.get("/api/health")
def health():
    """Состояние сервиса для страницы: когда последний раз собирались новости, сколько их за сутки, доступна ли
    модель и какая модель M5 стоит в ленте."""
    with closing(connect()) as conn:
        last = conn.execute("SELECT MAX(finished_at) FROM collect_runs").fetchone()[0]
        day = (datetime.now(timezone.utc) - timedelta(days=1)).isoformat()
        fresh = conn.execute("SELECT COUNT(DISTINCT COALESCE(group_id, id)) FROM news_items "
                             "WHERE COALESCE(published_at, fetched_at) >= ?", (day,)).fetchone()[0]
    with closing(feedback.connect()) as votes:
        marks = len(feedback.all_votes(votes))
    return {"status": "ok", "last_collected": last, "news_last_day": fresh, "model": _model_available(),
            "m5": next((p.stem for p in _m5_paths() if p.exists()), None), "feedback": marks}


@app.get("/api/companies")
def companies():
    return [{"id": c.id, "name": c.name, "industry": _e(factors.industry_label(c.industry))}
            for c in sorted(load_profiles().values(), key=lambda c: c.name.lower())]


@app.get("/api/company/{company_id}")
def company_profile(company_id: str):
    """Факты профиля, по которым ищутся новости."""
    company = _company(company_id)
    topics = vocabulary.load()["topics"]
    facts = {group: [{"text": _e(fact.value), "key": f"term:{fact.value}"} for fact in getattr(company, group)]
             for group in GROUPS}
    return {"name": company.name, "industry": _e(factors.industry_label(company.industry)),
            "description": _e(company.description), **facts,
            "topics": [{"text": _e(topics[topic.key]["name"]), "key": f"topic:{topic.key}"}
                       for topic in company.topics],
            "geo": [{"text": place, "key": f"geo:{place.lower()}"} for place in _places(company)]}


@app.get("/api/impact/{company_id}/{news_id}")
def news_impact(company_id: str, news_id: str):
    """Риск, возможность или фон для компании – по запросу для одной новости, ответ кэшируется."""
    company = _company(company_id)
    with closing(connect()) as conn:
        row = conn.execute("SELECT * FROM news_items WHERE id = ?", (news_id,)).fetchone()
        if row is None:
            raise HTTPException(404, "нет такой новости")
        item = translate.apply(conn, fulltext.apply(conn, [dict(row)]))[0]
    client = make_client()
    if isinstance(client, OffClient):
        raise HTTPException(503, "языковая модель выключена (LLM_BACKEND=off)")
    try:
        return impact.assess(client, company, item)
    except LLMUnavailable as error:
        raise HTTPException(503, str(error)) from error


@app.get("/api/feed/{company_id}")
def feed(company_id: str, method: str = "profile", hours: int = Query(72, ge=1, le=24 * 14),
         k: int = Query(20, ge=1, le=50), at: datetime | None = None):
    """Лента за `hours` часов до `at` (по умолчанию до текущего момента). С `at` ленту можно посмотреть на прошлую
    дату, например на конец dev, не открывая новостей test."""
    company = _company(company_id)
    now = (at if at.tzinfo else at.replace(tzinfo=timezone.utc)) if at else datetime.now(timezone.utc)
    with closing(connect()) as conn:
        items = load_slice(conn, now - timedelta(hours=hours), now)
    by_id = {item["id"]: item for item in items}
    if method == "profile":
        news = [_news(by_id[m.news_id], m.score, _evidence(m), [e.kind for e in m.evidence])
                for m in rank(company, items, now, k=k)]
    elif method == "links":
        news = _links(company, items, now, k, key=(company.id, hours, k, at.isoformat() if at else None))
        if isinstance(news, JSONResponse):
            return news
    elif method == "learned":
        news = _learned(company, items, now, k)
    else:
        raise HTTPException(400, "method – profile, links или learned")
    with closing(feedback.connect()) as votes:
        marks = feedback.votes(votes, company.id)
    return [{**n, "vote": marks.get(n["id"], 0)} for n in news]


class Counting:
    """Клиент модели, который считает вопросы: по нему страница показывает, сколько новостей модель уже прочитала."""

    def __init__(self, client):
        self.client, self.model, self.asked = client, client.model, 0

    def chat(self, messages):
        answer = self.client.chat(messages)
        self.asked += 1
        return answer


JOBS: dict[tuple, dict] = {}
JOBS_LOCK = threading.Lock()


def _links(company, items, now: datetime, k: int, key: tuple):
    """Лента M4 из фонового потока. Пока она считается, ответ 202 с числом прочитанных моделью новостей."""
    if get_settings().llm_backend == "off":
        raise HTTPException(503, "языковая модель выключена (LLM_BACKEND=off)")
    with JOBS_LOCK:
        job = JOBS.get(key)
        stale = job and job.get("finished") and key[3] is None and \
            datetime.now(timezone.utc) - job["finished"] > timedelta(minutes=LINKS_FRESH_MINUTES)
        if job and "error" in job:                    # ошибка показывается один раз, следующий запрос считает заново
            del JOBS[key]
            raise HTTPException(503, job["error"])
        if job is None or stale:
            if len(JOBS) >= 100:                      # одна запись на компанию и период, старые не нужны
                JOBS.pop(next(iter(JOBS)))
            ranker = LinkRanker(None, depth=10)       # клиент создается в потоке: кэш ответов – соединение SQLite,
            job = JOBS[key] = {"done": 0, "total": len(ranker.candidates(company, items, now))}  # а оно привязано
            threading.Thread(target=_run_links, args=(job, ranker, company, items, now, k), daemon=True).start()
    if "news" not in job:                             # к потоку, который его открыл
        client = job.get("client")
        return JSONResponse({"pending": True, "done": client.asked if client else 0, "total": job["total"]},
                            status_code=202)
    return job["news"]


def _run_links(job: dict, ranker: LinkRanker, company, items, now: datetime, k: int) -> None:
    facts = {fact.id: fact.text for fact in profile_facts(company)}
    facts["n1"] = "названа компания"
    keys = _link_keys(company)
    by_id = {item["id"]: item for item in items}
    try:
        ranker.client = job["client"] = Counting(make_client())
        judged = ranker.rank(company, items, now, k=k)
    except Exception as error:                        # noqa: BLE001 – ошибка потока показывается на странице
        job["error"] = f"модель не построила ленту: {error}"
        return
    job["news"] = [_news(by_id[j.news_id], j.score,
                         [{"reason": facts[link.fact], "quote": link.quote, "why": link.why, "fact": keys[link.fact]}
                          for link in j.links],
                         [link.kind for link in j.links])
                   for j in judged]
    job["finished"] = datetime.now(timezone.utc)


def _evidence(match) -> list[dict]:
    return [{"reason": _reason(e), "quote": e.fragments[0], "fact": _fact_key(e)} for e in match.evidence]


def _learned(company, items, now: datetime, k: int) -> list[dict]:
    """M5: модель сервиса (разметка dev и отметки пользователя), а если ее нет – модель эксперимента. Причины те же,
    что у M3: признаки модели – это признаки M3, BM25 и близость векторов."""
    model = _m5_model()
    if model is None:
        raise HTTPException(503, "M5 не обучен: он учится на разметке dev, см. раздел «Эксперимент» в README, "
                                 "затем uv run python -m backend.eval.run train")
    if not items:
        return []
    try:
        scores = model.predict_proba(learned.features(company, items, now, dense.make_embedder()))[:, 1]
    except LLMUnavailable as error:
        raise HTTPException(503, str(error)) from error
    matches = {m.news_id: m for m in rank(company, items, now, k=len(items))}
    order = sorted(range(len(items)), key=lambda i: (-scores[i], items[i]["id"]))[:k]
    news = []
    for i in order:
        match = matches.get(items[i]["id"])
        evidence = match.evidence if match else []
        news.append(_news(items[i], float(scores[i]), _evidence(match) if match else [], [e.kind for e in evidence]))
    return news


def _model_available() -> bool:
    settings = get_settings()
    if settings.llm_backend == "off":
        return False
    try:
        return httpx.get(settings.llm_base_url.rstrip("/") + "/models", timeout=1).status_code == 200
    except httpx.HTTPError:
        return False


def _m5_paths() -> list[Path]:
    return [RESULTS / "m5-service.pkl", RESULTS / "m5.pkl"]


def _m5_model():
    path = next((p for p in _m5_paths() if p.exists()), None)
    return pickle.loads(path.read_bytes())["training"].model if path else None


class Vote(BaseModel):
    company_id: str
    news_id: str
    vote: int = Field(ge=-1, le=1)
    at: datetime | None = None
    hours: int = Field(72, ge=1, le=24 * 14)


@app.post("/api/feedback")
def save_vote(body: Vote):
    """Отметка «полезно» (1), «не по делу» (-1) или снятие отметки (0)."""
    _company(body.company_id)
    at = body.at or datetime.now(timezone.utc)
    with closing(feedback.connect()) as votes:
        feedback.save(votes, body.company_id, body.news_id, body.vote,
                      at if at.tzinfo else at.replace(tzinfo=timezone.utc), body.hours)
    return {"ok": True}


TRAINING = {"state": "idle"}          # дообучение M5 на отметках: одно на сервис, идет в фоновом потоке
TRAINING_LOCK = threading.Lock()


@app.get("/api/train")
def training_status():
    return TRAINING


@app.post("/api/train", status_code=202)
def train_on_votes():
    """Дообучает M5 сервиса на разметке dev и отметках пользователя (то же, что `run train --feedback`). Около
    полуминуты: признаки считаются по окну каждой отметки. После обучения режим «обученная» берет новую модель."""
    with closing(feedback.connect()) as votes:
        marks = feedback.all_votes(votes)
    if not marks:                                     # отметки сняты: лента возвращается к модели эксперимента
        (RESULTS / "m5-service.pkl").unlink(missing_ok=True)
        raise HTTPException(400, "отметок нет, режим «обученная» использует модель эксперимента: отметьте новости "
                                 "кнопками «Полезно» и «Не по делу»")
    with TRAINING_LOCK:
        if TRAINING["state"] == "running":
            return TRAINING
        TRAINING.clear()
        TRAINING.update(state="running", votes=len(marks), useful=sum(row["vote"] > 0 for row in marks))
    threading.Thread(target=_train, daemon=True).start()
    return TRAINING


def _train() -> None:
    try:
        training = run.train_service(embedder=dense.make_embedder())   # векторы – тоже кэш SQLite, создается в потоке
    except Exception as error:                        # noqa: BLE001 – ошибка показывается на странице
        TRAINING.update(state="error", error=str(error))
        return
    TRAINING.update(state="done", model=training.chosen, pairs=training.pairs,
                    precision=round(training.cv[training.chosen], 3),
                    finished=datetime.now(timezone.utc).isoformat(timespec="seconds"))


@app.post("/api/digest.docx")
def digest_docx(body: digest.Digest):
    """Дайджест в Word из новостей, которые пользователь видит в ленте."""
    return Response(digest.to_docx(body), headers={"Content-Disposition": 'attachment; filename="digest.docx"'},
                    media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document")
