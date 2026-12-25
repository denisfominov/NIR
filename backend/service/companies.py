"""API профилей: список компаний, поиск в реестре, черновик профиля, правка и удаление."""

import re
import uuid
from collections import Counter
from contextlib import closing
from dataclasses import replace
from datetime import date, datetime, timedelta, timezone

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field, ValidationError

from backend import factors, vocabulary
from backend.company import catalog, checko, draft, registry, store
from backend.company.schema import FACT_GROUPS, CompanyProfile
from backend.llm.client import LLMUnavailable, make_client
from backend.match.tags import news_text
from backend.match.text import PhraseMatcher, lemmas
from backend.news.store import connect
from backend.news.window import load_window
from backend.service import feed, feedback, ready

router = APIRouter()
COMMON_SHARE = 0.015       # фраза, которая есть в большей доле новостей, слишком общая: приведет в ленту чужие новости
COMMON_FROM = 20           # новостей: в только что созданной базе их мало, и судить по доле рано
# слова о любом бизнесе: по отдельности они слишком общие, даже если за три дня встретились редко
GENERAL = {"выручка", "прибыль", "убыток", "доход", "расход", "продажа", "цена", "спрос", "рынок", "акция",
           "отчетность", "компания", "бизнес", "производство", "товар", "услуга", "клиент", "поставка", "инвестиция",
           "сотрудник"}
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
            "checked": store.checked(company).isoformat(), "old": date.today() - store.checked(company) > store.FRESH,
            "origin": store.origin(company_id), "profile": company.model_dump(mode="json")}


@router.put("/api/company/{company_id}")
def save_profile(company_id: str, raw: dict):
    """Сохраняет профиль из формы, для новой компании без ИНН вместо id приходит `new`. Слишком общие фразы для поиска
    убираются, форма о них предупреждает: рынок «Россия» привел бы в ленту треть всех новостей."""
    if company_id == "new":
        company_id = f"own-{uuid.uuid4().hex[:10]}"
    try:
        company = store.check({**raw, "id": company_id})
    except ValidationError as error:
        problems = [f"{FIELDS.get(str(e['loc'][0]) if e['loc'] else '', 'профиль')} – "
                    f"{str(e['ctx']['error']) if 'error' in e.get('ctx', {}) else 'заполнено неверно'}"
                    for e in error.errors()]
        raise HTTPException(422, "Профиль не сохранен: " + "; ".join(dict.fromkeys(problems))) from error
    facts = [fact for group in FACT_GROUPS for fact in getattr(company, group)]
    common = usage([term for fact in facts for term in fact.terms])[1]
    for fact in facts:
        fact.terms = [term for term in fact.terms if term not in common]
    store.save(company)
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
    """Компании реестров ФНС по названию или ИНН. `complete` – ответили ли все реестры."""
    asked = q.strip()
    if len(asked) < 3:
        raise HTTPException(422, "Введите хотя бы три буквы названия или ИНН.")
    if re.fullmatch(r"\d{10}", asked) and not registry.right_inn(asked):
        raise HTTPException(422, "Такого ИНН не бывает: не сходится контрольная цифра. Проверьте номер.")
    try:
        found, complete = registry.search(asked)
    except registry.RegistryError as error:
        raise HTTPException(503, str(error)) from error
    return {"complete": complete, "found": [
        {"inn": one.inn, "name": one.title, "region": one.region, "active": one.active,
         "industry": feed.plain(factors.industry_label(factors.industry_of(one.okved)) or "")} for one in found]}


def usage(phrases: list[str]) -> tuple[Counter, set[str]]:
    """Сколько новостей последних трех суток содержит каждая фраза и какие фразы слишком общие: частые или из одного
    слова о любом бизнесе."""
    now = datetime.now(timezone.utc)
    with closing(connect()) as conn:
        texts = [news_text(item) for item in load_window(conn, now - timedelta(days=3), now)]
    matcher = PhraseMatcher({phrase: [phrase] for phrase in phrases})
    counts = Counter(phrase for text in texts for phrase in matcher.find(text))
    limit = max(COMMON_FROM, COMMON_SHARE * len(texts))
    return counts, {phrase for phrase in set(phrases)
                    if counts[phrase] > limit or lemmas(phrase) in {(word,) for word in GENERAL}}


class Phrases(BaseModel):
    phrases: list[str] = Field(max_length=300)


@router.post("/api/phrases")
def phrase_usage(body: Phrases):
    """Проверка фраз профиля в форме: сколько новостей каждая из них находит и какие слишком общие."""
    counts, common = usage(body.phrases)
    return {"counts": {phrase: counts[phrase] for phrase in body.phrases}, "common": sorted(common)}


def drop_common(facts: dict[str, list[dict]]) -> dict[str, list[dict]]:
    """Факты без слишком общих фраз. Факт, у которого фраз не осталось, искать не по чему, и он убирается."""
    common = usage([term for group in facts.values() for fact in group for term in fact["terms"]])[1]
    kept = {group: [{**fact, "terms": [term for term in fact["terms"] if term not in common]} for fact in found]
            for group, found in facts.items()}
    return {group: [fact for fact in found if fact["terms"]] for group, found in kept.items()}


@router.get("/api/draft/{inn}")
def new_company(inn: str):
    """Черновик профиля по записи реестра, данным Чекко и справочнику отрасли. Он не сохраняется: пользователь
    сначала видит его в форме."""
    try:
        record = registry.record(inn)
    except registry.RegistryError as error:
        raise HTTPException(503, str(error)) from error
    if record is None:
        raise HTTPException(404, "Такого ИНН нет в реестре.")
    known = checko.card(inn, record.okved)
    if not record.okved and known:
        record = replace(record, okved=known["okved"], activity=known["activity"])
    found, facts = draft.from_registry(record), known.get("facts", {})
    if any(facts.values()):                           # подтвержденное контрактами стоит вместо догадок по отрасли
        found["sources"].append(checko.source(inn))
        found |= {group: rows for group, rows in facts.items() if rows}
    kept = drop_common({group: found[group] for group in FACT_GROUPS if group in found})
    ready.remember(kept)
    return found | kept


@router.get("/api/find-site")
def find_site(name: str = Query(min_length=2, max_length=200), inn: str = Query(pattern=r"^\d{10}(\d{2})?$")):
    """Вероятный сайт компании или пустая строка. `sure` – адрес известен Чекко или на сайте указан ИНН компании."""
    if site := checko.card(inn).get("site"):
        return {"site": site, "sure": True}
    site, sure = draft.find_site(name, inn)
    return {"site": site, "sure": sure}


@router.get("/api/typical")
def typical_facts(okved: str = Query(max_length=12)):
    """Типичные факты сферы деятельности: форма подставляет их, когда пользователь меняет сферу."""
    return drop_common(catalog.typical(okved))


class Site(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    site: str = Field(min_length=4, max_length=200)
    text: str = Field("", max_length=20_000)             # текст с сайта, если сам сервис открыть его не смог


@router.post("/api/site")
def facts_from_site(body: Site):
    """Факты для профиля с сайта компании, модель читает его две-три минуты. Слишком общие фразы убираются,
    а с ними и факты, которые больше не по чему искать. Если сайт не прочитан, ответ 502."""
    try:
        text = body.text.strip()[:draft.SITE_CHARS] or draft.site_text(body.site)
        facts, dropped = draft.read_site(make_client(max_tokens=2500, timeout=600), body.name, text)
    except draft.SiteError as error:
        raise HTTPException(502, str(error)) from error
    except LLMUnavailable as error:
        raise HTTPException(503, str(error)) from error
    facts["markets"], countries, regions = draft.split_places(facts["markets"])
    kept = drop_common(facts)
    ready.remember(kept)
    dropped += sum(len(facts[group]) - len(kept[group]) for group in facts)
    return {"facts": kept, "countries": countries, "operating_regions": regions, "dropped": dropped,
            "source": draft.site_source(body.site)}


class Ready(BaseModel):
    group: str
    value: str


@router.post("/api/ready/forget")
def forget_ready(body: Ready):
    """Убирает из списков формы значение, накопленное при сборке профилей."""
    ready.forget(body.group, body.value)
    return {"ok": True}


@router.get("/api/options")
def options():
    """Списки для формы профиля: отрасли и подотрасли с кодами ОКВЭД и типичными темами, готовые факты по отраслям и
    накопленные при сборке профилей (`added`), все темы, регионы и страны."""
    words = vocabulary.load()
    fields = [entry for section in ("industries", "branches") for entry in words[section].values()]
    return {"okved": [{"codes": entry["okved"], "name": feed.plain(entry["name"]),
                       "topics": factors.industry_factors(factors.industry_of(entry["okved"][0])),
                       "facts": catalog.field(entry["okved"][0])}
                      for entry in sorted(fields, key=lambda entry: entry["name"])],
            "facts": {key: catalog.options(key) for key in catalog.load()["fields"]},
            "markets": catalog.markets(),
            "added": ready.added(),
            "topics": {key: feed.plain(entry["name"]) for key, entry in words["topics"].items()},
            "countries": {name: feed.country(name) for name in sorted(words["countries"])},
            "regions": list(words["regions"])}
