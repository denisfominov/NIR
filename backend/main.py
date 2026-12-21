"""API сервиса: список компаний и лента новостей для выбранной компании с объяснением, почему новость в ленте.

Лента строится методом M3 по профилю. С `method=links` – методом M4 на языковой модели, если она включена. В ленте
M4 берет кандидатов из первых 10 новостей M3 и BM25, а не 30, как в эксперименте: иначе первый ответ на локальной
модели ждать несколько минут. Повторные запросы берутся из кэша.
"""

from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse

from backend import factors, vocabulary
from backend.company.load import load_profiles
from backend.eval.slice import load_slice
from backend.llm.client import LLMUnavailable, OffClient, make_client
from backend.match.links import LinkRanker, profile_facts
from backend.match.score import rank
from backend.news.store import connect

PAGE = Path(__file__).with_name("feed_page.html")

app = FastAPI(title="News Ranking", version="0.2.0")


def _company(company_id: str):
    companies = load_profiles()
    if company_id not in companies:
        raise HTTPException(404, "нет такой компании")
    return companies[company_id]


def _reason(evidence) -> str:
    """Признак M3 человеческими словами."""
    if evidence.kind == "name":
        return "названа компания"
    if evidence.kind == "term":
        return evidence.key.removeprefix("term:")
    if evidence.kind == "topic":
        return "тема: " + vocabulary.load()["topics"][evidence.key]["name"].lower()
    if evidence.kind == "industry":
        return "отрасль: " + factors.industry_label(evidence.key.removeprefix("industry:")).lower()
    return "география: " + evidence.key.split(":", 1)[1].title()


def _news(item, score: float, why: list[dict]) -> dict:
    return {"id": item["id"], "title": item["title"], "url": item["url"], "source": item["source"],
            "published_at": item["published_at"], "sources": item.get("group_size", 1), "score": round(score, 2),
            "why": why}


@app.get("/", response_class=HTMLResponse)
def page():
    return PAGE.read_text(encoding="utf-8")


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/companies")
def companies():
    return [{"id": c.id, "name": c.name, "industry": factors.industry_label(c.industry)}
            for c in sorted(load_profiles().values(), key=lambda c: c.name.lower())]


@app.get("/api/feed/{company_id}")
def feed(company_id: str, method: str = "profile", hours: int = 72, k: int = 20):
    company = _company(company_id)
    now = datetime.now(timezone.utc)
    items = load_slice(connect(), now - timedelta(hours=hours), now)
    by_id = {item["id"]: item for item in items}
    if method == "profile":
        return [_news(by_id[m.news_id], m.score,
                      [{"reason": _reason(e), "quote": e.fragments[0]} for e in m.evidence])
                for m in rank(company, items, now, k=k)]
    if method == "links":
        client = make_client()
        if isinstance(client, OffClient):
            raise HTTPException(503, "языковая модель выключена (LLM_BACKEND=off)")
        facts = {fact.id: fact.text for fact in profile_facts(company)}
        try:
            judged = LinkRanker(client, depth=10).rank(company, items, now, k=k)
        except LLMUnavailable as error:
            raise HTTPException(503, str(error)) from error
        return [_news(by_id[j.news_id], j.score,
                      [{"reason": facts[link.fact], "quote": link.quote, "why": link.why} for link in j.links])
                for j in judged]
    raise HTTPException(400, "method – profile или links")
