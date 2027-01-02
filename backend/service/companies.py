"""API профилей: список компаний, поиск в реестре, черновик профиля, правка и удаление."""

import re
import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
from itertools import chain

from fastapi import APIRouter, Body, HTTPException, Query
from pydantic import BaseModel, Field, ValidationError

from backend import factors, vocabulary
from backend.company import catalog, checko, document, draft, intro, payments, press, registry, store, wiki
from backend.company.schema import FACT_GROUPS, CompanyProfile
from backend.llm import turn
from backend.llm.client import LLMUnavailable, make_client
from backend.match.tags import news_text
from backend.match.text import PhraseMatcher, ambiguous, lemmas
from backend.news.store import connect
from backend.news.window import load_window
from backend.service import feed, feedback, pairs, ready

router = APIRouter()
COMMON_SHARE = 0.015       # фраза, которая есть в большей доле новостей, слишком общая: приведет в ленту чужие новости
COMMON_FROM = 20           # новостей: в только что созданной базе их мало, и судить по доле рано
# слова о любом бизнесе и о любой программе: по отдельности они слишком общие, даже если за три дня встретились редко
GENERAL = {"выручка", "прибыль", "убыток", "доход", "расход", "продажа", "цена", "спрос", "рынок", "акция",
           "отчетность", "компания", "бизнес", "производство", "товар", "услуга", "клиент", "поставка", "инвестиция",
           "закупка", "сотрудник", "приложение", "сервис", "программа", "платформа", "сайт"}
ADDRESSES = 3              # сайт компании и еще две страницы о ней
MONTHS = timedelta(days=90)                           # за сколько дней читаются новости о самой компании
FIELDS = {"name": "название", "okved": "ОКВЭД", "region": "регион", "operating_regions": "регионы",
          "countries": "страны", "topics": "темы", "sources": "источники", "inn": "ИНН"}


def company_or_404(company_id: str) -> CompanyProfile:
    companies = store.profiles()
    if company_id not in companies:
        raise HTTPException(404, "нет такой компании")
    return companies[company_id]


@router.get("/api/companies")
def companies():
    return [{"id": c.id, "name": c.name, "inn": c.inn, "aliases": c.aliases,
             "industry": feed.plain(factors.industry_label(c.industry) or "")}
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
            "competitors": [{"text": fact.value, "key": f"rival:{fact.value}"} for fact in company.competitors or []],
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
    ready.remember({group: [fact.model_dump() for fact in getattr(company, group) if fact.terms]
                    for group in FACT_GROUPS})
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
            pairs.forget(saved, company_id)
    return {"ok": True}


def _asked(query: str) -> str:
    """Запрос для реестра. ИНН копируют с пробелами, дефисами, словом «ИНН» и вместе с КПП, лишнее убирается."""
    digits = re.sub(r"[\W_]+|инн|кпп", "", query, flags=re.IGNORECASE)
    if re.fullmatch(r"\d{10}(\d{9})?", digits):
        return digits[:10]
    return digits if re.fullmatch(r"\d{12,13}", digits) else query.strip()


@router.get("/api/registry")
def find_company(q: str = Query(min_length=2, max_length=100)):
    """Компании реестров ФНС по названию или ИНН и `articles` – статьи Википедии о компаниях, которые так называются.
    `complete` – ответили ли все источники, `company` – id компании, если она в сервисе уже есть."""
    asked = _asked(q)
    if len(re.findall(r"[^\W_]", asked)) < 2:
        raise HTTPException(422, "Введите хотя бы две буквы названия или ИНН.")
    if re.fullmatch(r"\d{12}", asked):
        raise HTTPException(422, "ИНН из 12 цифр у предпринимателей и физических лиц. Сервис составляет профили "
                                 "организаций, их ИНН из 10 цифр.")
    if re.fullmatch(r"\d{10}", asked) and not registry.right_inn(asked):
        raise HTTPException(422, "Такого ИНН не бывает: не сходится контрольная цифра. Проверьте номер.")
    with ThreadPoolExecutor(1) as pool:
        reading = pool.submit(lambda: [] if asked.isdigit() else wiki.companies(asked))
        try:
            (found, complete), refusal = registry.search(asked), None
        except registry.RegistryError as error:
            found, complete, refusal = [], False, error
    try:
        articles = reading.result()
    except wiki.WikiError:
        articles, complete = [], False
    if refusal and not articles:
        raise HTTPException(503, str(refusal))
    known = store.profiles()
    ours = {name.lower(): one.id for one in known.values() for name in (one.name, one.inn or "")}
    checked = {one.inn: one.okved for one in known.values()}        # в реестре у «Магнита» аренда, в профиле розница
    return {"complete": complete,
            "articles": [{**one, "company": ours.get(registry.tidy(wiki.short(one["title"])).lower(), "")}
                         for one in articles],
            "found": [{"inn": one.inn, "company": ours.get(one.inn, ""), "name": one.title, "region": one.region,
                       "active": one.active, "exact": registry.exact(asked, one),
                       "industry": _industry(checked.get(one.inn, one.okved))}
                      for one in found]}


def usage(phrases: list[str], names: list[str] = ()) -> tuple[Counter, set[str]]:
    """Сколько новостей последних трех суток содержит каждая фраза и какие фразы слишком общие: частые или из одного
    слова о любом бизнесе. `names` – имена конкурентов: общими они не бывают и ищутся как имена собственные."""
    now = datetime.now(timezone.utc)
    with closing(connect()) as conn:
        texts = [news_text(item) for item in load_window(conn, now - timedelta(days=3), now)]
    matcher = PhraseMatcher({phrase: [phrase] for phrase in (*phrases, *names)}, strict=filter(ambiguous, names))
    counts = Counter(phrase for text in texts for phrase in matcher.find(text))
    limit = max(COMMON_FROM, COMMON_SHARE * len(texts))
    return counts, {phrase for phrase in set(phrases)
                    if counts[phrase] > limit or lemmas(phrase) in {(word,) for word in GENERAL}}


class Phrases(BaseModel):
    phrases: list[str] = Field(max_length=300)
    names: list[str] = Field([], max_length=100)


@router.post("/api/phrases")
def phrase_usage(body: Phrases):
    """Проверка фраз профиля в форме: сколько новостей каждая из них находит и какие слишком общие."""
    counts, common = usage(body.phrases, body.names)
    return {"counts": {phrase: counts[phrase] for phrase in (*body.phrases, *body.names)}, "common": sorted(common)}


def drop_common(facts: dict[str, list[dict]]) -> dict[str, list[dict]]:
    """Факты без слишком общих фраз. Факт, у которого фраз не осталось, искать не по чему, и он убирается."""
    common = usage([term for group in facts.values() for fact in group for term in fact["terms"]])[1]
    kept = {group: [{**fact, "terms": [term for term in fact["terms"] if term not in common]} for fact in found]
            for group, found in facts.items()}
    return {group: [fact for fact in found if fact["terms"]] for group, found in kept.items()}


def distinct(facts: dict[str, list[dict]], known: list[str] = ()) -> dict[str, list[dict]]:
    """Каждая фраза ищет один факт. То же значение в другой форме («грузовые автомобили» после «грузовой автомобиль») и
    фраза, которая уже есть у другого факта или в `known`, убираются: на балл M3 они не влияют, но одно слово новости
    стояло бы в основаниях несколькими фактами. Новые фразы того же факта из второго источника переходят к первому."""
    seen, kept = {ready.key_of(phrase) for phrase in known}, {group: [] for group in facts}
    for group, found in facts.items():
        for fact in found:
            terms = [term for term in fact["terms"] if ready.key_of(term) not in seen]
            seen |= {ready.key_of(term) for term in terms}
            same = next((old for old in kept[group] if ready.key_of(old["value"]) == ready.key_of(fact["value"])), None)
            if same:
                same["terms"] += terms
            elif terms:
                kept[group].append({**fact, "terms": terms})
    return kept


@router.get("/api/draft/{inn}")
@turn.taken()
def new_company(inn: str):
    """Черновик профиля по записи реестра, данным Чекко, статье Википедии и справочнику отрасли. Он не сохраняется:
    пользователь сначала видит его в форме. `article` и `site` – статья и адрес сайта, которые прочтет модель, `hint` –
    что пользователю стоит проверить, `offers` – темы, которые стоит добавить, судя по отчетности."""
    try:
        record = registry.record(inn)
    except registry.RegistryError as error:
        raise HTTPException(503, str(error)) from error
    if record is None:
        raise HTTPException(404, "Такого ИНН нет в реестре.")
    with ThreadPoolExecutor(4) as pool:                 # источники друг от друга не зависят и спрашиваются разом
        contracts = pool.submit(checko.card, inn, record.okved)
        reading = pool.submit(lambda: intro.read(wiki.card(registry.tidy(record.title))))
        codes = pool.submit(lambda: [] if wiki.clear(record.okved) else registry.activities(inn))
        money = pool.submit(payments.statement, record)
    known, listed = contracts.result(), record.okved
    # в выписке ЕГРЮЛ основной код есть и у компании с закрытой отчетностью
    for okved, activity in [*codes.result()[:1], (known.get("okved", ""), known.get("activity", ""))]:
        if okved and not wiki.clear(record.okved):
            record = replace(record, okved=okved, activity=activity)
    code = record.okved
    try:
        about, silent = reading.result(), ""
    except wiki.WikiError as error:                   # черновик собирается из остальных источников
        about, silent = {}, f"{error} Чтобы добавить описание, сферу и другие названия, откройте форму еще раз. "
    title = about.get("title", "")
    record, about = draft.with_article(record, about)
    if title and not about:
        silent = f"Статья Википедии «{title}» о компании из другой сферы, поэтому в профиле ее нет. "
    if not wiki.clear(record.okved):                  # по коду холдинга «Инарктике» достались бы конкуренты Сбербанка
        record = replace(record, okved="", activity="")
    found, rows = compose(record, about, known.get("facts", {})), money.result()
    text, offers = payments.money(rows)
    if text:
        found |= {"finance": text, "sources": [*found["sources"], payments.statement_source(record, rows["year"])]}
    return found | {"offers": offers,
                    "hint": (silent + _what_to_check(listed, code, record.okved, about) + _no_goods(found)).strip()}


@router.get("/api/draft")
@turn.taken()
def company_from_article(article: str = Query(min_length=1, max_length=200)):
    """Черновик профиля по статье Википедии: у торговой марки записи в реестре нет."""
    try:
        about = intro.read(wiki.card(article, chosen=True))
    except wiki.WikiError as error:
        raise HTTPException(503, f"{error} Повторите через минуту.") from error
    if not about:
        raise HTTPException(404, "Статьи о такой компании нет.")
    places = wiki.regions(about)                      # один регион – там компания и находится, несколько – где работает
    home = places[0] if len(places) == 1 else ""
    record, about = draft.with_article(registry.Record("", wiki.short(about["title"]), home, True), about)
    sphere = f"По ней же определена сфера «{_industry(record.okved)}», проверьте ее" if record.okved else \
        "Сферу по ней определить не удалось, выберите ее сами"
    found, full = compose(record, about, {}), registry.tidy(wiki.bare(about["title"]))
    if full != found["name"]:
        found["aliases"].insert(0, full)
    return found | {
        "operating_regions": places if len(places) > 1 else [],
        "hint": f"Название и описание взяты из статьи Википедии «{about['title']}». {sphere} и "
                f"{'проверьте' if home else 'укажите'} регион.{_no_goods(found)}"}


def _industry(okved: str) -> str:
    """Название подотрасли, а если ее нет – отрасли по коду ОКВЭД."""
    field = factors.field_of(okved)
    return feed.plain(factors.field_label(field)) if field else ""


def compose(record: registry.Record, about: dict, facts: dict) -> dict:
    """Черновик из записи реестра, статьи `about` и фактов `facts` из контрактов."""
    found = draft.from_registry(record)
    if about:
        found["description"] = wiki.first_sentence(about["about"]) or found["description"]
        found["sources"].append(wiki.source(about))
        common = usage(about.get("names", []))[1]
        found["aliases"] += [name for name in about.get("names", []) if name not in common]
        told = wiki.products(about)                   # подтвержденное стоит перед догадками по отрасли
        found["products"] = told + [fact for fact in found.get("products", [])
                                    if fact["value"].lower() not in {one["value"].lower() for one in told}]
    if any(facts.values()):                           # подтвержденное контрактами стоит вместо догадок по отрасли
        found["sources"].append(checko.source(record.inn))
        found |= {group: rows for group, rows in facts.items() if rows}
    # кирпичному заводу справочник предлагал закупать кирпич: одну фразу ищет один факт, продукция первой
    kept = distinct(drop_common({group: found[group] for group in FACT_GROUPS if group in found}))
    kept["competitors"] = catalog.competitors([record.okved], [found["name"], *found["aliases"]])
    return found | kept | {"article": about.get("title", ""), "site": about.get("site", "")}


def _no_goods(found: dict) -> str:
    """У проката машин или проектного института товаров в статье нет, и лента держалась бы на догадках отрасли."""
    if found.get("products"):
        return ""
    return (" Товары и услуги в источниках не названы: впишите в «Продукцию», что компания продает или делает, "
            "например «аренда автомобилей».")


def _what_to_check(listed: str, code: str, okved: str, about: dict) -> str:
    """Подсказка над формой: откуда взята сфера деятельности и та ли компания в статье. `listed` – код из отчетности,
    `code` – с учетом выписки ЕГРЮЛ, `okved` – выбранный."""
    hint = f"Описание взято из статьи Википедии «{about['title']}», проверьте, что она об этой компании. " if about \
        else ""
    if not okved:
        return hint + "По реестру не видно, чем занимается компания. Выберите сферу сами."
    if okved != code:
        why = f"стоит код {code}, по нему" if code else "нет кода ОКВЭД, поэтому"
        return hint + (f"В реестре {why} не видно, чем занимается компания. По Википедии определена "
                       f"сфера «{_industry(okved)}», проверьте ее.")
    if code != listed:
        return hint + f"Сфера «{_industry(okved)}» определена по основному коду выписки ЕГРЮЛ, проверьте ее."
    return hint


@router.get("/api/find-site")
def find_site(name: str = Query(min_length=2, max_length=200), inn: str = Query(pattern=r"^\d{10}(\d{2})?$"),
              known: str = Query("", max_length=300)):
    """Вероятный сайт компании или пустая строка. `sure` – адрес известен Чекко или на сайте указан ИНН компании.
    `known` – сайт из Викиданных, другой ищется, только если такого адреса уже нет."""
    if known and not draft.gone(known):
        return {"site": known, "sure": True}
    if site := checko.card(inn).get("site"):
        return {"site": site, "sure": True}
    site, sure = draft.find_site(name, inn, old=known)
    return {"site": site, "sure": sure}


@router.get("/api/typical")
def typical_facts(okved: str = Query(max_length=12)):
    """Типичные факты сферы деятельности: форма подставляет их, когда пользователь меняет сферу."""
    return drop_common(catalog.typical(okved)) | {"competitors": catalog.competitors([okved], [])}


class Site(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    aliases: list[str] = Field([], max_length=50)        # по ним ищутся новости о самой компании
    site: str = Field("", max_length=600)                # адреса через запятую или пробел, первый – сайт компании
    article: str = Field("", max_length=200)             # название статьи Википедии о компании
    text: str = Field("", max_length=20_000)             # текст с сайта, если сам сервис открыть его не смог
    report: str = Field("", max_length=20_000)           # страницы годового отчета, их выбирает /api/document
    report_title: str = Field("", max_length=200)
    known: list[str] = Field([], max_length=500)         # фразы, которые уже есть в форме


@router.post("/api/document")
def read_document(content: bytes = Body(media_type="application/pdf")):
    """Страницы годового отчета, на которых сказано о продукции, сырье, покупателях и рынках. Файл не сохраняется."""
    try:
        text, pages, total = document.excerpt(content)
    except document.DocumentError as error:
        raise HTTPException(422, str(error)) from error
    return {"text": text, "pages": pages, "total": total}


@router.post("/api/payments")
def read_payments(okved: str = Query("", max_length=12), content: bytes = Body(media_type="text/plain")):
    """Поставщики, покупатели, закупки и темы из выписки банка в формате 1С. Файл и суммы не сохраняются."""
    try:
        found = payments.from_bank(content)
    except payments.PaymentsError as error:
        raise HTTPException(422, str(error)) from error
    offered = catalog.options(catalog.field(okved)).get("inputs", []) if okved else []
    bought = PhraseMatcher({fact["value"]: fact["terms"] for fact in offered}).find(found.pop("purposes"))
    facts = found["facts"] | {"inputs": [{**fact, "source": payments.BANK} for fact in offered
                                         if fact["value"] in bought]}
    return {**found, "facts": drop_common(facts), "source": payments.bank_source()}


def _news_about(names: list[str]) -> str:
    now = datetime.now(timezone.utc)
    with closing(connect()) as conn:
        return press.about([name for name in names if name.strip()], load_window(conn, now - MONTHS, now))


def _texts(body: Site) -> list[tuple[dict, str, str]]:
    """Источники, из которых просили взять факты: запись для профиля, текст и почему его нет. Страницы загружаются
    одновременно."""
    sites = re.split(r"[\s,;]+", body.site.strip())[:ADDRESSES] if body.site.strip() else []
    own = body.text.strip()[:draft.SITE_CHARS]                         # текст главного сайта пользователь вставил сам

    def read(place: tuple[int, str]) -> tuple[dict, str, str]:
        number, site = place
        source = draft.site_source(site, number)
        try:
            return source, own if own and not number else draft.site_text(site), ""
        except draft.SiteError as error:
            return source, "", str(error)

    with ThreadPoolExecutor(ADDRESSES + 1) as pool:
        pages = pool.map(read, enumerate(sites))
        article = pool.submit(wiki.article, body.article) if body.article else None
    found = [(document.source(body.report_title), body.report.strip(), "")] if body.report.strip() else []
    found += pages
    if own and not sites:
        found.append(({"id": "site", "title": "Текст о компании", "url": None, "accessed": date.today().isoformat()},
                      own, ""))
    if article:
        text = article.result()
        found.append(({"id": wiki.SOURCE, "title": "Википедия"}, text, "" if text else "Статья не открылась."))
    text = _news_about([body.name, *body.aliases])
    return [*found, (press.source(), text, "" if text else "За три месяца в заголовках новостей компания не названа.")]


@router.post("/api/site")
@turn.taken()
def facts_from_site(body: Site):
    """Факты для профиля из годового отчета, с сайта компании и других страниц о ней, из статьи Википедии и из новостей,
    где компания названа. Модель читает их несколько минут. Слишком общие фразы убираются, а с ними и факты, которые
    больше не по чему искать. `read` – что дал каждый источник или почему он не прочитан. Если читать нечего, ответ
    502."""
    texts = _texts(body)
    problem = next((problem for source, _, problem in texts if problem and source["id"] == "site"), "")
    if not any(text for _, text, _ in texts):
        raise HTTPException(502, problem or "Укажите адрес сайта.")
    facts, dropped = {group: [] for group in FACT_GROUPS}, 0
    try:
        for source, text, _ in texts:
            said = press.SAID if source["id"] == press.SOURCE else "Текст сайта"
            client = make_client(max_tokens=2500, timeout=600)
            found, wrong = draft.read_site(client, body.name, text, source["id"], said)
            dropped += wrong
            for group in FACT_GROUPS:
                facts[group] += found[group]
    except LLMUnavailable as error:
        raise HTTPException(503, str(error)) from error
    for group in ("products", "inputs", "customers", "suppliers"):     # страна среди поставщиков – это тоже место
        facts["markets"] += [fact for fact in facts[group] if draft.is_place(fact["value"])]
        facts[group] = [fact for fact in facts[group] if not draft.is_place(fact["value"])]
    places = {}                                          # страна или регион и источник, который назвал их первым
    for fact in facts["markets"]:
        for place in chain(*draft.split_places([fact])[1:]):
            places.setdefault(place, fact["source"])
    facts["markets"], countries, regions = draft.split_places(facts["markets"])
    kept = drop_common(distinct(facts, body.known))
    dropped += sum(len(facts[group]) - len(kept[group]) for group in facts)
    count = Counter([fact["source"] for found in kept.values() for fact in found] + list(places.values()))
    return {"facts": kept, "countries": countries, "operating_regions": regions, "dropped": dropped,
            "sources": [source for source, text, _ in texts if source["id"] != wiki.SOURCE and text
                        and (count[source["id"]] or source["id"] != press.SOURCE)],
            "read": [{"name": source["title"], "url": source.get("url") or "", "facts": count[source["id"]],
                      "problem": problem} for source, _, problem in texts],
            "problem": problem}


class Ready(BaseModel):
    group: str
    value: str


@router.post("/api/ready/forget")
def forget_ready(body: Ready):
    """Убирает из списков формы значение, накопленное при сборке профилей."""
    ready.forget(body.group, body.value)
    return {"ok": True}


def main_first(codes: list[str]) -> list[str]:
    """Коды сферы, первым тот, который форма запишет в профиль: из отрасли, к которой относится большинство кодов. Для
    «Машиностроения и станков» первой в словаре стоит обработка металла, а это код металлургии."""
    industry, _ = Counter(map(factors.industry_of, codes)).most_common(1)[0]
    return sorted(codes, key=lambda code: factors.industry_of(code) != industry)


@router.get("/api/options")
def options():
    """Списки для формы профиля: отрасли и подотрасли с кодами ОКВЭД и типичными темами, готовые факты по отраслям и
    накопленные при сборке профилей (`added`), все темы, регионы и страны."""
    words = vocabulary.load()
    fields = [(entry["name"], main_first(entry["okved"]))
              for section in ("industries", "branches") for entry in words[section].values()]
    return {"okved": [{"codes": codes, "name": feed.plain(name), "topics": catalog.topics(codes[0]),
                       "facts": catalog.field(codes[0])} for name, codes in sorted(fields)],
            "facts": {key: catalog.options(key) for key in catalog.load()["fields"]},
            "markets": catalog.markets(),
            "competitors": catalog.all_competitors(),
            "added": ready.added(),
            "topics": {key: feed.plain(entry["name"]) for key, entry in words["topics"].items()},
            "countries": {name: feed.country(name) for name in sorted(words["countries"])},
            "regions": list(words["regions"])}
