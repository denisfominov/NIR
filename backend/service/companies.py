"""API профилей: список компаний, поиск в реестре, черновик профиля, правка и удаление."""

import time
from collections import Counter
from contextlib import closing
from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field, ValidationError

from backend import factors, vocabulary
from backend.company import draft, registry, store
from backend.company.schema import FACT_GROUPS, CompanyProfile
from backend.llm.client import LLMUnavailable, make_client
from backend.match.tags import news_text
from backend.match.text import PhraseMatcher
from backend.news.store import connect
from backend.news.window import load_window
from backend.service import feed, feedback

router = APIRouter()
COMMON_SHARE = 0.015       # фраза, которая есть в большей доле новостей, слишком общая: приведет в ленту чужие новости
FIELDS = {"name": "название", "okved": "ОКВЭД", "region": "регион", "operating_regions": "регионы",
          "countries": "страны", "topics": "темы", "sources": "источники", "inn": "ИНН"}


def company_or_404(company_id: str) -> CompanyProfile:
    companies = store.profiles()
    if company_id not in companies:
        raise HTTPException(404, "нет такой компании")
    return companies[company_id]


@router.get("/api/companies")
def companies():
    return [{"id": c.id, "name": c.name, "inn": c.inn, "industry": feed.plain(factors.industry_label(c.industry) or "")}
            for c in sorted(store.profiles().values(), key=lambda c: c.name.lower())]


@router.get("/api/company/{company_id}")
def company_profile(company_id: str):
    """Факты профиля, по которым ищутся новости, и сам профиль для формы."""
    company = company_or_404(company_id)
    topics = vocabulary.load()["topics"]
    facts = {group: [{"text": feed.plain(fact.value), "key": f"term:{fact.value}"} for fact in getattr(company, group)]
             for group in FACT_GROUPS}
    return {"name": company.name, "industry": feed.plain(factors.industry_label(company.industry) or ""),
            "description": feed.plain(company.description), **facts,
            "topics": [{"text": feed.plain(topics[topic.key]["name"]), "key": f"topic:{topic.key}"}
                       for topic in company.topics],
            "geo": [{"text": place, "key": f"geo:{place.lower()}"} for place in feed.places(company)],
            "origin": store.origin(company_id), "profile": company.model_dump(mode="json")}


@router.put("/api/company/{company_id}")
def save_profile(company_id: str, raw: dict):
    """Сохраняет профиль из формы. Для новой компании без ИНН вместо id приходит `new`."""
    if company_id == "new":
        company_id = f"own-{int(time.time())}"
    try:
        company = store.save({**raw, "id": company_id})
    except ValidationError as error:
        problems = [f"{FIELDS.get(str(e['loc'][0]) if e['loc'] else '', 'профиль')} – "
                    f"{str(e['ctx']['error']) if 'error' in e.get('ctx', {}) else 'заполнено неверно'}"
                    for e in error.errors()]
        raise HTTPException(422, "Профиль не сохранен: " + "; ".join(dict.fromkeys(problems))) from error
    return {"id": company.id}


@router.delete("/api/company/{company_id}")
def remove_profile(company_id: str):
    """Убирает правки пользователя: добавленная компания удаляется, исправленный профиль становится исходным."""
    company_or_404(company_id)
    origin = store.origin(company_id)
    if not origin:
        raise HTTPException(400, "это исходный профиль, правок в нем нет")
    store.remove(company_id)
    if origin == "added":                             # компании больше нет, и ее отметки обучению не нужны
        with closing(feedback.connect()) as saved:
            feedback.clear(saved, company_id)
    return {"ok": True}


@router.get("/api/registry")
def find_in_registry(q: str = Query(min_length=3, max_length=100)):
    """Компании реестра ФНС по названию или ИНН."""
    try:
        found = registry.search(q.strip())
    except registry.RegistryError as error:
        raise HTTPException(503, str(error)) from error
    return [{"inn": one.inn, "name": one.title, "region": one.region, "active": one.active,
             "industry": feed.plain(factors.industry_label(factors.industry_of(one.okved)) or "")} for one in found]


def usage(phrases: list[str]) -> tuple[Counter, int]:
    """Сколько новостей последних трех суток содержит каждая фраза и сколько всего новостей."""
    now = datetime.now(timezone.utc)
    with closing(connect()) as conn:
        texts = [news_text(item) for item in load_window(conn, now - timedelta(days=3), now)]
    matcher = PhraseMatcher({phrase: [phrase] for phrase in phrases})
    return Counter(phrase for text in texts for phrase in matcher.find(text)), len(texts)


class Phrases(BaseModel):
    phrases: list[str] = Field(max_length=300)


@router.post("/api/phrases")
def phrase_usage(body: Phrases):
    """Проверка фраз профиля в форме: сколько новостей каждая из них находит и какие слишком общие."""
    counts, total = usage(body.phrases)
    return {"news": total, "counts": {phrase: counts[phrase] for phrase in body.phrases},
            "common": [phrase for phrase in body.phrases if counts[phrase] > COMMON_SHARE * total]}


@router.get("/api/draft/{inn}")
def new_company(inn: str):
    """Черновик профиля по записи реестра. Он не сохраняется: пользователь сначала видит его в форме."""
    try:
        record = registry.record(inn)
    except registry.RegistryError as error:
        raise HTTPException(503, str(error)) from error
    if record is None:
        raise HTTPException(404, "Такого ИНН нет в реестре.")
    return draft.from_registry(record)


class Site(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    site: str = Field(min_length=4, max_length=200)


@router.post("/api/site")
def facts_from_site(body: Site):
    """Факты для профиля с сайта компании. Слишком общие фразы для поиска убираются. Модель читает сайт около
    минуты."""
    try:
        facts, dropped = draft.read_site(make_client(max_tokens=2500), body.name, draft.site_text(body.site))
    except (draft.SiteError, LLMUnavailable) as error:
        raise HTTPException(503, str(error)) from error
    counts, total = usage([term for group in facts.values() for fact in group for term in fact["terms"]])
    for fact in (fact for group in facts.values() for fact in group):
        fact["terms"] = [term for term in fact["terms"] if counts[term] <= COMMON_SHARE * total]
    return {"facts": facts, "dropped": dropped, "source": draft.site_source(body.site)}


@router.get("/api/options")
def options():
    """Списки словаря для формы профиля: отрасли и подотрасли с кодами ОКВЭД, темы, регионы и страны."""
    words = vocabulary.load()
    fields = [entry for section in ("industries", "branches") for entry in words[section].values()]
    return {"okved": [{"codes": entry["okved"], "name": feed.plain(entry["name"])}
                      for entry in sorted(fields, key=lambda entry: entry["name"])],
            "topics": {key: feed.plain(entry["name"]) for key, entry in words["topics"].items()},
            "countries": {name: feed.country(name) for name in sorted(words["countries"])},
            "regions": list(words["regions"])}
