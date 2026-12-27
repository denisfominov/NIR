"""Лента компании для страницы: порядок трех методов, поправка на отметки, поиск и причины, почему новость показана.

У новости есть уровень связи `level` (названа компания, затронуты ее продукты и рынки или только отрасль и темы) и
причины `why`. Ключ факта в причине общий для M3 и M4: по нему страница считает, сколько новостей дал каждый факт
профиля, фильтрует ленту, а отметки пользователя меняют вес факта (`by_feedback`). Если фразы нет в заголовке и
анонсе, причина содержит фрагмент статьи с ней (`place`). M4 и M5 получают `job`: их первый расчет идет минуты
(модель читает новости, считаются векторы), поэтому он работает в фоне и сообщает прогресс, см.
`backend/service/jobs.py`.
"""

import pickle
import re
from contextlib import closing
from datetime import datetime, timedelta

from backend import factors, vocabulary
from backend.company import catalog, store
from backend.company.schema import FACT_GROUPS
from backend.llm.client import make_client
from backend.match import dense, learned
from backend.match.links import GROUPS, SERVICE_DEPTH, LinkRanker, profile_facts
from backend.match.score import Weights, freshness, rank
from backend.match.search import search
from backend.match.tags import news_text
from backend.match.text import PhraseMatcher
from backend.news.sources import TITLES, safe_url
from backend.news.store import connect, members
from backend.news.window import load_window
from backend.service import feedback, training

# уровень связи по самому прямому признаку
LEVELS = {"name": "company", "term": "business"}
LONGEST = 50               # больше новостей страница не просит
GUESS = 0.5                # вес типичного для отрасли факта, который пользователь не подтвердил
LOOSE = 10                 # сколько новостей с частью слов запроса показать, если всех слов нет ни в одной
AROUND = 40                # знаков статьи до и после найденной фразы
# заголовок биржевой сводки: индекс или рынок акций в целом. Компания бывает в ней лишь в списке подорожавших бумаг
MARKET = re.compile(r"индекс\w* (мосбирж|ртс|московской бирж|\w+ фондовой бирж)|^рынок акций|рынке акций|"
                    r"фондовые индексы|(российск|американск|европейск|азиатск)\w+ (фондов\w+ )?рын\w+ "
                    r"(акций|утром|не устоял|растерял|растет|снижается|закрыл|открыл|завершил)", re.IGNORECASE)
# заголовок о том, что кто-то высказался или с кем-то встретился. Предложения и предупреждения ведомств сюда не входят:
# за ними идут решения
SAID = re.compile(r"\b(заяви|рассказа|прокомментирова|призва|отмети|назва|оцени|объясни|высказа|напомни|усомни|"
                  r"спрогнозирова|поздрави|пообеща|посоветова|обсуди)(л|ла|ли)\b|"
                  r"\b(считает|считают|прогнозирует|призывает)\b|"
                  r"\b(встрети(лся|лась|лись)|посети(л|ла|ли)|обсудят|прове(л|ла|ли|дет|дут) (\w+ )?"
                  r"(встреч|переговор|совещани)\w+|(примет|примут) участие|итоги (визит|встреч|переговор)\w*)\b|"
                  r"^(эксперт|аналитик|экономист|политолог)\w* |"
                  r"(?-i:^[А-ЯЁ][а-яё]+(-[А-ЯЁ][а-яё]+)?( [А-ЯЁ][а-яё]+)?: )",
                  re.IGNORECASE)


def plain(text: str) -> str:
    """«е» вместо «ё» в тексте страницы. Словарь и профили не меняются: их текст входит в промпт M4 и ключ кэша."""
    return text.replace("ё", "е").replace("Ё", "Е")


def _lower(label: str) -> str:
    """Строчная первая буква, аббревиатуры («IT и связь», «ЖКХ») остаются как есть."""
    return label if label[:2].isupper() else label[:1].lower() + label[1:]


def country(name: str) -> str:
    """В словаре страны заглавными: «ЮЖНАЯ КОРЕЯ» – «Южная Корея», а «США» и «ОАЭ» не меняются."""
    if len(name) < 4:
        return name.upper()
    return re.sub(r" (?:И |Д')", lambda found: found[0].lower(), name.title())     # «Босния и Герцеговина»


def places(company) -> list[str]:
    found = [company.region, *company.operating_regions, *map(country, company.countries)]
    return list(dict.fromkeys(place for place in found if place))


def _topic(key: str) -> str:
    return "тема: " + _lower(vocabulary.load()["topics"][key]["name"])


def _reason(evidence) -> str:
    """Признак M3 человеческими словами."""
    if evidence.kind == "name":
        return "названа компания"
    if evidence.key.startswith("rival:"):
        return "конкурент " + evidence.key.removeprefix("rival:")
    if evidence.kind == "term":
        return evidence.key.removeprefix("term:")
    if evidence.kind == "topic":
        return _topic(evidence.key)
    if evidence.kind == "industry":
        return "отрасль: " + _lower(factors.field_label(evidence.key))
    kind, place = evidence.key.split(":", 1)
    return "география: " + (place if kind == "region" else country(place))


def _fact_key(evidence) -> str:
    """Ключ факта профиля для признака M3: `term:<факт>`, `rival:<конкурент>`, `topic:<тема>`, `geo:<место>`."""
    if evidence.kind in ("name", "industry"):
        return evidence.kind
    if evidence.kind == "topic":
        return f"topic:{evidence.key}"
    if evidence.kind == "geo":
        return "geo:" + evidence.key.split(":", 1)[1].lower()
    return evidence.key


def _kind(fact: str) -> str:
    """Вид признака по ключу факта. Конкурент весит столько же, сколько продукция и рынки."""
    kind = fact.split(":")[0]
    return "term" if kind == "rival" else kind


def link_keys(company) -> dict[str, str]:
    """Те же ключи по номерам фактов, которые возвращает модель в M4 (`p1`, `t2`, `g1`)."""
    keys = {"n1": "name", "o1": "industry"}
    for group, (prefix, _) in GROUPS.items():
        keys.update({f"{prefix}{n}": f"term:{fact.value}" for n, fact in enumerate(getattr(company, group), 1)})
    keys.update({f"t{n}": f"topic:{topic.key}" for n, topic in enumerate(company.topics, 1)})
    keys.update({f"g{n}": f"geo:{place.lower()}" for n, place in enumerate(places(company), 1)})
    return keys


def _short(text: str, size: int = 300) -> str:
    """Начало текста до целого слова."""
    return text if len(text) <= size else text[:size].rsplit(" ", 1)[0].rstrip(" ,.;:–-") + "…"


def _place(quote: str, seen: str, body: str) -> str:
    """Фрагмент статьи с найденной фразой, если на странице ее не видно: иначе непонятно, откуда взялась связь."""
    phrase = re.compile(r"\b" + r"\W+".join(re.findall(r"\w+", plain(quote))) + r"\b", re.I)
    if phrase.search(plain(seen)):
        return ""
    for line in plain(body).split("\n"):
        if found := phrase.search(line):
            start, end = found.start() - AROUND, found.end() + AROUND
            before = "…" + line[start:found.start()].partition(" ")[2] if start > 0 else line[:found.start()]
            after = line[found.end():]
            return before + found.group() + (_short(after, AROUND) if end < len(line) else after)
    return ""


def _news(item, score: float, why: list[dict], kinds: set[str], doubts=()) -> dict:
    level = next((LEVELS[kind] for kind in LEVELS if kind in kinds), "industry" if kinds else "other")
    news = {"id": item["id"], "title": item["title"], "url": safe_url(item["url"]), "level": level,
            "summary": _short(item.get("summary", "")), "source": TITLES.get(item.get("source_id", ""), item["source"]),
            "published_at": item["published_at"], "score": round(score, 2), "doubts": list(doubts), "why": []}
    seen = f"{news['title']}\n{news['summary']}"
    for reason in why:
        # для географии место в статье не нужно: упоминание города ничего не объясняет
        place = "" if reason["fact"].startswith("geo:") else _place(reason["quote"], seen, item.get("body") or "")
        seen += "\n" + place
        news["why"].append({**reason, "reason": plain(reason["reason"]), "place": place})
    news["market"], news["said"] = _market(item["title"], why), bool(SAID.search(item["title"]))
    return news


def _market(title: str, why: list[dict]) -> bool:
    """Биржевая сводка, которую страница сворачивает. Если ее заголовок о компании или ее рынке, она остается в ленте.
    События в других странах не сворачиваются: урожай в Китае важен производителю удобрений."""
    direct = any(_kind(r["fact"]) in LEVELS and r["quote"] and r["quote"].lower() in title.lower() for r in why)
    return bool(MARKET.search(title)) and not direct


def _matched(item, match, score: float | None = None) -> dict:
    """Новость с причинами M3. `match` пуст, если признаков профиля в новости нет. Сомнения указываются, только если
    порядок задает балл M3: в поиске и в M5 балл другой (`score`)."""
    evidence = match.evidence if match else []
    why = [{"reason": _reason(e), "quote": e.fragments[0], "fact": _fact_key(e)} for e in evidence]
    if score is None:
        return _news(item, match.score, why, {e.kind for e in evidence}, match.doubts)
    return _news(item, score, why, {e.kind for e in evidence})


def by_profile(company, items, now: datetime, job=None) -> list[dict]:
    by_id = {item["id"]: item for item in items}
    return [_matched(by_id[match.news_id], match) for match in rank(company, items, now, k=len(items))]


def by_query(company, items, now: datetime, query: str, any_word: int = 0) -> list[dict]:
    """Новости, найденные по словам. Балл – совпадение с запросом, умноженное на свежесть и на (1 + сумма весов
    признаков M3): из новостей, одинаково подходящих к запросу, выше та, что связана с компанией. С `any_word`
    берется столько новостей, где есть хотя бы одно слово запроса."""
    found = search(items, query, any_word)
    matches = {match.news_id: match for match in rank(company, [item for item, *_ in found], now, k=len(found))}
    news = []
    for item, similarity, sentence in found:
        match, fresh = matches.get(item["id"]), freshness(item["published_at"], now, Weights().half_life_hours)
        entry = _matched(item, match, similarity * (fresh + (match.score if match else 0.0)))
        entry["why"].insert(0, {"reason": "слова запроса", "quote": sentence[:200], "fact": "query"})
        news.append(entry)
    return sorted(news, key=lambda entry: (entry["score"], entry["published_at"]), reverse=True)


class Reader(LinkRanker):
    """M4, который сообщает расчету, сколько новостей прочитает модель и сколько уже прочитала."""

    def __init__(self, client, job):
        super().__init__(client, depth=SERVICE_DEPTH, refined=True)
        self.job = job

    def candidates(self, company, items, now: datetime) -> list:
        found = super().candidates(company, items, now)
        self.job.total = len(found)
        return found

    def judge(self, company, item, now: datetime):
        judged = super().judge(company, item, now)
        self.job.step()
        return judged


def by_links(company, items, now: datetime, job) -> list[dict]:
    """Причины подписаны так же, как в M3. Пояснение модели остается только у продукции, сырья и рынков: связь с ними
    бывает неочевидной, а у остальных фактов хватает цитаты."""
    facts = {fact.id: fact.text for fact in profile_facts(company)}
    facts.update({"n1": "названа компания", "o1": "отрасль: " + _lower(factors.industry_label(company.industry) or ""),
                  **{f"t{n}": _topic(topic.key) for n, topic in enumerate(company.topics, 1)},
                  **{f"g{n}": f"география: {place}" for n, place in enumerate(places(company), 1)}})
    keys, by_id = link_keys(company), {item["id"]: item for item in items}
    return [_news(by_id[j.news_id], j.score,
                  [{"reason": facts[link.fact], "quote": link.quote, "fact": keys[link.fact],
                    "why": plain(link.why) if link.kind == "term" else ""} for link in j.links],
                  {link.kind for link in j.links}, j.doubts)
            for j in Reader(make_client(), job).rank(company, items, now, k=len(items))]


def by_learned(company, items, now: datetime, job) -> list[dict]:
    """Порядок по M5, причины те же, что у M3: признаки модели – это признаки M3, BM25 и близость векторов."""
    if not items:
        return []
    model, embedder = pickle.loads(training.current_model().read_bytes())["training"].model, dense.make_embedder()
    if embedder is not None:                              # векторы новых новостей: партиями, чтобы был виден прогресс
        texts = [news_text(item)[:dense.NEWS_CHARS] for item in items]
        job.total = len(texts)
        for start in range(0, len(texts), dense.BATCH):
            embedder.embed(texts[start:start + dense.BATCH])
            job.step(len(texts[start:start + dense.BATCH]))
    scores = model.predict_proba(learned.features(company, items, now, embedder))[:, 1]
    matches = {match.news_id: match for match in rank(company, items, now, k=len(items))}
    order = sorted(range(len(items)), key=lambda i: (-scores[i], items[i]["id"]))[:LONGEST]
    return [_matched(items[i], matches.get(items[i]["id"]), float(scores[i])) for i in order]


METHODS = {"profile": by_profile, "links": by_links, "learned": by_learned}


def by_feedback(news: list[dict], weights: dict[str, float]) -> list[dict]:
    """Порядок с поправкой на отметки: балл новости умножается на средний множитель ее фактов, где каждый факт взят с
    весом своего вида признака из M3. Без отметок порядок не меняется."""
    def correction(entry) -> float:
        facts = {why["fact"]: getattr(Weights(), _kind(why["fact"])) for why in entry["why"]}
        return sum(weight * weights.get(fact, 1.0) for fact, weight in facts.items()) / sum(facts.values())
    if not weights:
        return news
    news = [{**entry, "score": round(entry["score"] * correction(entry), 2)} for entry in news]
    return sorted(news, key=lambda entry: entry["score"], reverse=True)


def _add_outlets(conn, news: list[dict], now: str) -> None:
    """Другие издания с той же новостью (вышедшие до `now`) и время, когда новость впервые попала в базу."""
    for n in news:
        ids = members(conn, n["id"])
        rows = conn.execute(
            f"SELECT source_id, source, url, saved_at FROM news_items WHERE id IN ({', '.join('?' * len(ids))}) "
            "AND COALESCE(published_at, fetched_at) < ? ORDER BY COALESCE(published_at, fetched_at)",
            (*ids, now)).fetchall()
        outlets = {TITLES.get(row["source_id"], row["source"]): safe_url(row["url"]) for row in reversed(rows)}
        n["outlets"] = [{"name": name, "url": url} for name, url in reversed(outlets.items()) if name != n["source"]]
        n["saved_at"] = min((row["saved_at"] for row in rows), default="")


def window(company, now: datetime, hours: int, exclude: bool = True) -> list[dict]:
    """Новости за `hours` часов до `now` без тех, где есть слова-исключения из профиля."""
    with closing(connect()) as conn:
        items = load_window(conn, now - timedelta(hours=hours), now)
    if not company.exclude or not exclude:
        return items
    unwanted = PhraseMatcher({"exclude": company.exclude})
    return [item for item in items if not unwanted.find(news_text(item))]


def build(company, method: str, now: datetime, hours: int, query: str = "", job=None) -> dict:
    """Все новости ленты по порядку на момент `now`. Он возвращается вместе с новостями: по нему отметка пользователя
    запоминает, какое окно новостей было на экране. Новости со словами-исключениями находит только поиск. `loose` –
    всех слов запроса нет ни в одной новости, показаны новости с частью слов."""
    items, loose = window(company, now, hours, exclude=not query), False
    if query:
        news = by_query(company, items, now, query)
        if not news:
            news = by_query(company, items, now, query, LOOSE)
            loose = bool(news)
    else:
        news = METHODS[method](company, items, now, job)
    return {"at": now.isoformat(), "found": len(news), "news": news, "loose": loose}


def guess_weights(company) -> dict[str, float]:
    """Множитель фактов, которые сервис подставил по отрасли, а пользователь не подтвердил. В профилях эксперимента
    таких фактов нет."""
    if company is None:
        return {}
    facts = [("term", fact) for group in FACT_GROUPS for fact in getattr(company, group)]
    facts += [("rival", fact) for fact in company.competitors or []]
    return {f"{kind}:{fact.value}": GUESS for kind, fact in facts if fact.source == catalog.SOURCE}


def page(found: dict, company_id: str, k: int, taught: bool) -> dict:
    """Первые `k` новостей для страницы: с поправкой на отметки (`taught`), самими отметками и другими изданиями."""
    with closing(connect()) as conn, closing(feedback.connect()) as saved:
        weights = feedback.fact_weights(saved, company_id)
        guesses = guess_weights(store.profiles().get(company_id))
        both = weights | {fact: weight * weights.get(fact, 1.0) for fact, weight in guesses.items()}
        news = (by_feedback(found["news"], both) if taught else found["news"])[:k]
        _add_outlets(conn, news, found["at"])
        grades = {}                                       # главная запись группы повторов со временем может смениться
        for mark in feedback.marks(saved, company_id):
            grades.update(dict.fromkeys(members(conn, mark["news_id"]), mark["grade"]))
    return {**found, "news": [{**n, "grade": grades.get(n["id"], "")} for n in news], "weights": weights}
