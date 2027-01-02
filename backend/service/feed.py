"""Лента компании для страницы: отбор и порядок новостей, поправка на отметки, поиск и причины, почему новость показана.

У новости есть уровень связи `level` (названа компания, затронуты ее продукты и рынки или только отрасль и темы) и
причины `why`. По ключу факта в причине страница считает, сколько новостей дал каждый факт профиля, фильтрует ленту, а
отметки пользователя меняют вес факта (`by_feedback`). Если фразы нет в заголовке и анонсе, причина содержит фрагмент
статьи с ней (`place`). К новостям, найденным по словам (M3), добавляются близкие к профилю по смыслу
(`backend/service/meaning.py`), их показ разрешает только модель. M5 получает `job`: первый расчет идет до минуты,
поэтому он работает в фоне и сообщает прогресс, см. `backend/service/jobs.py`.
"""

import pickle
import re
from collections import Counter
from contextlib import closing
from datetime import datetime, timedelta

from backend import factors, vocabulary
from backend.company import catalog, store
from backend.company.schema import FACT_GROUPS
from backend.match import ask, dense, learned
from backend.match.context import ALIEN, DEPTH, NEUTRAL
from backend.match.score import Weights, freshness, rank
from backend.match.search import search
from backend.match.tags import news_text
from backend.match.text import PhraseMatcher, lemmas
from backend.news.sources import TITLES, safe_url
from backend.news.store import connect, members
from backend.news.window import load_window
from backend.service import check, feedback, meaning, pairs, training

# уровень связи по самому прямому признаку
LEVELS = {"name": "company", "term": "business"}
LONGEST = 200              # больше новостей страница не просит
AGED = 2 / 3               # за какую часть периода новость теряет половину балла: 48 часов в ленте за трое суток
GUESS = 0.5                # вес типичного для отрасли факта, который пользователь не подтвердил
NEAR = 1.0                 # балл новости, найденной по смыслу: половина веса фразы профиля
NOTICED = 1.0              # такая новость показывается, если модель видит связь не слабее этой
CAP = 2.0                  # во сколько раз, как считает страница, проверка может поднять балл непроверенной новости
EVENT = 1.5                # с этого балла связи новость – событие для компании, а не фон, о ней приходит уведомление
FUSED, RANK = 30, 60       # сколько первых новостей каждого списка учитывает поиск по вопросу и сглаживание места
LOOSE = 10                 # сколько новостей с частью слов запроса показать, если всех слов нет ни в одной
AROUND = 40                # знаков статьи до и после найденной фразы
TOGETHER = 2               # новостей одной общей темы страница показывает подряд, остальные сворачивает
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

# похожие новости ленты: общих слов в заголовках не меньше трех и не меньше 60% более короткого
COMMON, SHARE = 3, 0.6
CLOSE, ALIKE, WITHIN = 2, 0.87, 24 * 3600     # или столько общих слов, такая близость векторов и разница в секундах
FILLER = set("в во и на с со о об от до из к ко за по у для не что как а но или же это при под его их быть свой "
             "который еще более год россия российский рф".split())


def aged(hours: int) -> Weights:
    """Веса M3 для ленты за `hours` часов. За двое суток новость теряет половину балла, как в эксперименте, а в длинной
    ленте медленнее: иначе новость месячной давности не поднялась бы выше сегодняшней, какой бы важной ни была."""
    return Weights(half_life_hours=max(Weights().half_life_hours, hours * AGED))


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
            "original": item.get("title_original", ""),                       # заголовок до перевода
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
    """Новость с причинами M3, первой стоит самая весомая: по ней пользователь судит о связи. `match` пуст, если
    признаков профиля в новости нет. Сомнения указываются, только если порядок задает балл M3: в поиске и в M5 балл
    другой (`score`)."""
    weights = Weights()
    evidence = sorted(match.evidence if match else [], reverse=True,
                      key=lambda e: getattr(weights, e.kind) * (weights.title_bonus if e.in_title else 1))
    why = [{"reason": _reason(e), "quote": e.fragments[0], "fact": _fact_key(e)} for e in evidence]
    if score is None:
        return _news(item, match.score, why, {e.kind for e in evidence}, match.doubts)
    return _news(item, score, why, {e.kind for e in evidence})


def by_profile(company, items, now: datetime, job=None, weights: Weights = Weights()) -> list[dict]:
    by_id = {item["id"]: item for item in items}
    return [_matched(by_id[match.news_id], match) for match in rank(company, items, now, len(items), weights)]


def by_meaning(company, items, now: datetime, words: list[dict], weights: Weights = Weights()) -> list[dict]:
    """Близкие к фактам профиля новости, которых нет среди первых `DEPTH` найденных по словам (`words`). У части из них
    слова профиля тоже есть, но дали слишком мало баллов: тогда причины дополняются, а балл берется больший. У остальных
    цитировать нечего."""
    by_id, worded = {item["id"]: item for item in items}, {entry["id"]: entry for entry in words}
    found = []
    for news_id, fact in meaning.near(company, items, {entry["id"] for entry in words[:DEPTH]}).items():
        item, reason = by_id[news_id], {"reason": fact, "quote": "", "fact": f"term:{fact}"}
        entry = _news(item, NEAR * freshness(item["published_at"], now, weights.half_life_hours), [reason], {"term"})
        if other := worded.get(news_id):
            new = entry["why"] if reason["fact"] not in {why["fact"] for why in other["why"]} else []
            level = other["level"] if other["level"] == "company" else entry["level"]
            entry = {**other, "level": level, "score": max(entry["score"], other["score"]), "why": other["why"] + new}
        found.append(entry)
    return found


def by_query(company, items, now: datetime, query: str, any_word: int = 0,
             weights: Weights = Weights()) -> list[dict]:
    """Новости, найденные по словам. Балл – совпадение с запросом, умноженное на свежесть и на (1 + сумма весов
    признаков M3): из новостей, одинаково подходящих к запросу, выше та, что связана с компанией. С `any_word`
    берется столько новостей, где есть хотя бы одно слово запроса."""
    found = search(items, query, any_word)
    matches = {match.news_id: match for match in rank(company, [item for item, *_ in found], now, len(found), weights)}
    news = []
    for item, similarity, sentence in found:
        match, fresh = matches.get(item["id"]), freshness(item["published_at"], now, weights.half_life_hours)
        entry = _matched(item, match, similarity * (fresh + (match.score if match else 0.0)))
        entry["why"].insert(0, {"reason": "слова запроса", "quote": _short(sentence, 200), "fact": "query"})
        news.append(entry)
    return sorted(news, key=lambda entry: (entry["score"], entry["published_at"]), reverse=True)


def is_question(query: str) -> bool:
    return bool(re.search(r"\w.*\?\s*$", query, re.S))


def by_question(company, items, now: datetime, question: str, weights: Weights = Weights()) -> list[dict]:
    """Новости, по которым модель ответит на вопрос. Вопрос редко повторяет слова новостей, поэтому складываются места
    новости в трех списках: по словам вопроса, по близости к нему и по профилю компании (reciprocal rank fusion)."""
    items = ask.without_reviews(question, items)
    by_id = {item["id"]: item for item in items}
    matches = {match.news_id: match for match in rank(company, items, now, len(items), weights)}
    words = {item["id"]: sentence for item, _, sentence in search(items, question, any_word=FUSED)}
    scores: Counter = Counter()
    for order in (words, meaning.closest([question], items, FUSED), matches):
        for place, news_id in enumerate(list(order)[:FUSED]):
            scores[news_id] += 1 / (RANK + place)
    news = []
    for news_id, score in scores.most_common(ask.NEWS):
        entry = _matched(by_id[news_id], matches.get(news_id), score)
        entry["why"].insert(0, {"reason": "вопрос", "quote": _short(words.get(news_id, ""), 200), "fact": "query"})
        news.append(entry)
    return news


def by_learned(company, items, now: datetime, job, weights: Weights = Weights()) -> list[dict]:
    """Порядок по M5, причины те же, что у M3: признаки модели – это признаки M3, BM25 и близость векторов."""
    if not items:
        return []
    model, embedder = pickle.loads(training.current_model().read_bytes())["training"].model, dense.make_embedder()
    if embedder is not None:                              # векторы новых новостей: партиями, чтобы был виден прогресс
        texts = [news_text(item)[:dense.NEWS_CHARS] for item in items]
        job.total, job.label = len(texts), "Готовлю новости к сравнению"
        for start in range(0, len(texts), dense.BATCH):
            embedder.embed(texts[start:start + dense.BATCH])
            job.step(len(texts[start:start + dense.BATCH]))
    scores = model.predict_proba(learned.features(company, items, now, embedder))[:, 1]
    matches = {match.news_id: match for match in rank(company, items, now, len(items), weights)}
    order = sorted(range(len(items)), key=lambda i: (-scores[i], items[i]["id"]))[:LONGEST]
    return [_matched(items[i], matches.get(items[i]["id"]), float(scores[i])) for i in order]


METHODS = {"profile": by_profile, "learned": by_learned}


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


def by_context(news: list[dict], scores: dict[str, float]) -> list[dict]:
    """Порядок по произведению балла новости и балла ее связи с компанией (`scores`)."""
    news = [{**entry, "score": round(entry["score"] * scores.get(entry["id"], NEUTRAL), 2)} for entry in news]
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
    items, loose, weights = window(company, now, hours, exclude=not query), False, aged(hours)
    if query:
        news = (by_question if is_question(query) else by_query)(company, items, now, query, weights=weights)
        if not news and not is_question(query):
            news = by_query(company, items, now, query, LOOSE, weights)
            loose = bool(news)
    else:
        news = METHODS[method](company, items, now, job, weights)
    near = [] if query or method != "profile" else by_meaning(company, items, now, news, weights)
    ids = {entry["id"] for entry in [*news, *near]}
    vectors = {} if query else meaning.vectors([item for item in items if item["id"] in ids])
    return {"at": now.isoformat(), "found": len(news), "news": news, "near": near, "loose": loose, "vectors": vectors}


def similar(news: list[dict], vectors: dict | None = None) -> dict[str, str]:
    """{новость: похожая на нее новость выше}. Повторы одного сообщения склеены еще при сборе, а здесь собираются
    новости, которые написаны по-разному: принятие пакета санкций и его подробности, курс доллара за соседние дни.
    Заголовки об одном событии бывают разными, поэтому новости за сутки с двумя общими словами сравниваются еще и по
    векторам начала текста `vectors`, причем со всеми новостями группы: третья похожа на вторую, а не на первую."""
    vectors = vectors or {}

    def one_event(entry, lead) -> bool:
        first, second = vectors.get(entry["id"]), vectors.get(lead["id"])
        if first is None or second is None or float(first @ second) < ALIKE:
            return False
        times = [datetime.fromisoformat(n["published_at"]) for n in (entry, lead)]
        return abs((times[0] - times[1]).total_seconds()) <= WITHIN
    leads, under = [], {}
    for entry in news:
        if entry["market"] or entry.get("unrelated"):     # их страница и так сворачивает
            continue
        words = {word for word in lemmas(entry["title"]) if len(word) > 1 and word not in FILLER}
        for lead, known in leads:
            common = len(words & known)
            alike = lead["id"] not in under and common >= COMMON and common >= SHARE * min(len(words), len(known))
            if alike or common >= CLOSE and one_event(entry, lead):
                under[entry["id"]] = under.get(lead["id"], lead["id"])
                break
        leads.append((entry, words))
    return under


def common_topics(news: list[dict]) -> dict[str, str]:
    """{новость: тема} для новостей, связанных с компанией только общими темами. Страница показывает две первые
    новости темы, иначе все первое место занимает, например, ключевая ставка. Если тем несколько, берется та, что
    встречается чаще."""
    found = {}
    for entry in news:
        facts = [why["fact"] for why in entry["why"]]
        if entry["level"] == "industry" and all(fact.startswith(("topic:", "geo:")) for fact in facts):
            found[entry["id"]] = [fact for fact in facts if fact.startswith("topic:")]
    counts = Counter(topic for topics in found.values() for topic in topics)
    return {news_id: max(topics, key=counts.get) for news_id, topics in found.items() if topics}


def visible(news: list[dict], count: int) -> list[str]:
    """Первые `count` новостей, которые страница показывает, не сворачивая: их разбирает модель."""
    seen, found = Counter(), []
    for entry in news:
        if entry["market"] or entry["unrelated"] or entry["context"] is None or entry["under"]:
            continue
        seen[entry["topic"]] += 1
        if not entry["topic"] or seen[entry["topic"]] <= TOGETHER:
            found.append(entry["id"])
    return found[:count]


def candidates(found: dict, weights: dict[str, float], depth: int) -> tuple[list[dict], list[dict], list[str]]:
    """Новости, найденные по словам, и близкие по смыслу, все с поправкой `weights`, и номера тех, что проверяет модель:
    `depth` первых и все близкие по смыслу, начиная с самых высоких баллов. Биржевые сводки не проверяются."""
    news = by_feedback(found["news"], weights)
    first = [n for n in news if not n["market"]][:depth]
    chosen = {n["id"] for n in first}
    near = by_feedback([n for n in found.get("near", ()) if n["id"] not in chosen and not n["market"]], weights) \
        if first else []
    return news, near, [n["id"] for n in sorted(first + near, key=lambda n: -n["score"])]


def checked(news: list[dict], near: list[dict], first: list[str], scores: dict[str, float]) -> list[dict]:
    """Новости проверенной ленты: из `first` и биржевые сводки. Найденная по смыслу остается, если модель видит связь,
    даже когда в ней есть и слова профиля: по словам она в `first` не вошла."""
    words = set(first) - {n["id"] for n in near}
    return [n for n in news if n["market"] or n["id"] in words] + [n for n in near
                                                                  if scores.get(n["id"], 0) >= NOTICED]


def settle(news: list[dict], waiting: float, cap: float) -> None:
    """Отмечает новости, места которых уже не изменятся (`settled`): страница показывает их сразу, пока модель читает
    остальные. `waiting` – самый большой балл среди непроверенных, `cap` – во сколько раз проверка может его поднять."""
    for entry in news:
        entry["settled"] = not waiting or not entry["market"] and entry["context"] is not None \
            and entry["score"] >= cap * waiting


def arrange(news: list[dict], near: list[dict], first: list[str], scores: dict[str, float], taught: bool = True,
            cap: float = CAP, vectors: dict | None = None) -> list[dict]:
    """Порядок ленты и пометки новостей по ответам модели `scores`. `context` – балл связи (None, если модель новость не
    читала), `unrelated` – связи нет, `settled` – место уже не изменится, `under` – похожая новость выше, `topic` –
    общая тема. Балл новости умножается на балл связи от 0 до 3, но больше чем вдвое растет редко, поэтому по умолчанию
    `cap` равен 2. Как это сказывается на первой десятке, считает `backend/eval/depth.py`. Порядок M5 (`taught=False`)
    от ответов не зависит: новость на месте, когда проверены все, кто выше."""
    unread = set(first) - set(scores)
    waiting = max((n["score"] for n in [*news, *near] if n["id"] in unread), default=0)
    news = checked(news, near, first, scores) if first else news
    news = [{**n, "context": scores.get(n["id"])} for n in (by_context(news, scores) if taught else news)]
    for n in news:
        n["unrelated"] = n["context"] is not None and n["context"] < ALIEN
    settle(news, waiting, cap if taught else 1)
    under = similar(news, vectors)
    topics = common_topics([n for n in news if not (n["market"] or n["unrelated"] or n["id"] in under)])
    return [{**n, "under": under.get(n["id"], ""), "topic": topics.get(n["id"], "")} for n in news]


def guess_weights(company) -> dict[str, float]:
    """Множитель фактов, которые сервис подставил по отрасли, а пользователь не подтвердил. В профилях эксперимента
    таких фактов нет."""
    if company is None:
        return {}
    facts = [("term", fact) for group in FACT_GROUPS for fact in getattr(company, group)]
    facts += [("rival", fact) for fact in company.competitors or []]
    return {f"{kind}:{fact.value}": GUESS for kind, fact in facts if fact.source == catalog.SOURCE}


def page(found: dict, company_id: str, k: int, taught: bool, depth: int = 0, recall: bool = False) -> dict:
    """Первые `k` новостей для страницы: с поправкой порядка (`taught`), отметками и другими изданиями. С `depth` в
    ленте остаются столько первых новостей, найденные по смыслу и биржевые сводки, пометки новостей описаны в `arrange`.
    `first` – новости для проверки, `unread` – еще не проверенные. С `recall` непроверенные стоят по ответам, которые
    модель дала до правки профиля, `earlier` – сколько таких."""
    with closing(connect()) as conn, closing(feedback.connect()) as saved:
        weights = feedback.fact_weights(saved, company_id)
        company = store.profiles().get(company_id)
        guesses = guess_weights(company)
        both = weights | {fact: weight * weights.get(fact, 1.0) for fact, weight in guesses.items()}
        news, near, first = candidates(found, both if taught else {}, depth if company else 0)
        grades = {}                                       # главная запись группы повторов со временем может смениться
        for mark in feedback.marks(saved, company_id):
            grades.update(dict.fromkeys(members(conn, mark["news_id"]), (mark["grade"], mark["reason"])))
        scores = check.scores(conn, company, first) if first else {}
        unread = [news_id for news_id in first if news_id not in scores]
        earlier = pairs.remember(saved, company, first, scores) if first else {}
        if recall:
            scores = earlier | scores
        for news_id in set(scores) & {news_id for news_id, (grade, _) in grades.items() if grade != "useless"}:
            scores[news_id] = max(scores[news_id], NEUTRAL)     # пользователь видит связь, которой не нашла модель
        news = arrange(news, near, first, scores, taught, vectors=found.get("vectors"))[:k]
        for n in news:
            n["grade"], n["reason"] = grades.get(n["id"], ("", ""))
        _add_outlets(conn, news, found["at"])
    return {"at": found["at"], "found": found["found"], "news": news, "weights": weights, "first": first,
            "unread": unread, "earlier": len(earlier) if recall else 0, "loose": found.get("loose", False)}
