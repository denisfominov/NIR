"""Метод M4: языковая модель находит связи новости с фактами профиля, код проверяет каждую связь по цитате.

Модель получает пронумерованные факты профиля и текст новости и возвращает список связей «факт – цитата». Связь
принимается, только если факт с таким номером есть в профиле и цитата дословно и целыми словами есть в тексте
новости. Регистр, «ё» и знаки между словами не различаются, форма слова различается. Для факта «компания» цитата еще должна содержать ее
название или другое имя из профиля. Остальные связи отбрасываются и считаются в статистике: доля отброшенных
показывает, как часто модель выдумывает. Балл считается как в M3 (`backend/match/score.py`): вид связи –
вес, вид считается один раз, цитата из заголовка дает бонус, география без других связей дает 0, итог умножается на
свежесть.

Модель дорогая, поэтому M4 – второй этап. Кандидаты – объединение первых `depth` новостей M3 и BM25, модель
оценивает только их. Новость, которую не нашел ни один из этих методов, M4 тоже не покажет.
"""

import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from backend import factors, vocabulary
from backend.company.schema import CompanyProfile
from backend.llm.client import MAX_ERRORS_IN_ROW, LLMUnavailable, parse_json
from backend.eval.baselines import by_bm25
from backend.match.score import Weights, freshness, matcher_for, rank
from backend.match.text import lemmas

PROMPT_VERSION = "links_v1"
PROMPT = Path(__file__).resolve().parents[1] / "llm" / "prompts" / f"{PROMPT_VERSION}.md"
MAX_NEWS_CHARS = 2500
MIN_QUOTE_CHARS = 3

# раздел профиля -> вид признака из M3, чтобы веса и абляция были общими
GROUPS = {"products": ("p", "продукт"), "inputs": ("r", "сырье и затраты"), "markets": ("m", "рынок"),
          "customers": ("c", "покупатели"), "suppliers": ("s", "поставщики")}


@dataclass(frozen=True)
class FactRef:
    id: str
    kind: str
    text: str


@dataclass
class Link:
    fact: str
    kind: str
    quote: str
    why: str
    in_title: bool = False


@dataclass
class Judgement:
    news_id: str
    score: float
    links: list[Link] = field(default_factory=list)
    rejected: Counter = field(default_factory=Counter)


def profile_facts(company: CompanyProfile) -> list[FactRef]:
    """Факты профиля с короткими номерами, которые модель возвращает обратно."""
    facts = [FactRef("n1", "name", f"компания: {', '.join([company.name, *company.aliases])}")]
    industry = company.industry
    if industry:
        facts.append(FactRef("o1", "industry", f"отрасль: {factors.industry_label(industry)}"))
    for group, (prefix, label) in GROUPS.items():
        for number, fact in enumerate(getattr(company, group), 1):
            facts.append(FactRef(f"{prefix}{number}", "term", f"{label}: {fact.value}"))
    topics = vocabulary.load()["topics"]
    for number, topic in enumerate(company.topics, 1):
        facts.append(FactRef(f"t{number}", "topic", f"тема: {topics[topic.key]['name']} – {topic.reason}"))
    countries = [country.title() for country in company.countries]
    places = [company.region, *company.operating_regions, *countries]
    for number, place in enumerate(dict.fromkeys(places), 1):
        facts.append(FactRef(f"g{number}", "geo", f"география: {place}"))
    return facts


def news_text(item) -> tuple[str, str]:
    """Заголовок и текст, который видит модель. Цитаты проверяются по этому же тексту."""
    title = item.get("title", "")
    parts = [title, item.get("summary", ""), item.get("body", "")]
    text = "\n".join(dict.fromkeys(part for part in parts if part))
    return title, text[:MAX_NEWS_CHARS]


def messages(company: CompanyProfile, item) -> list[dict]:
    facts = "\n".join(f"{fact.id} – {fact.text}" for fact in profile_facts(company))
    _, text = news_text(item)
    user = f"Компания: {company.name}\n{company.description}\n\nФакты профиля:\n{facts}\n\nНовость:\n{text}"
    return [{"role": "system", "content": PROMPT.read_text(encoding="utf-8")}, {"role": "user", "content": user}]


_QUOTES = str.maketrans({"«": '"', "»": '"', "„": '"', "“": '"', "”": '"', "'": '"', "ё": "е", "Ё": "е",
                         " ": " ", "–": "-", "—": "-"})


def normalize(text: str) -> str:
    text = text.translate(_QUOTES).lower()
    return re.sub(r"\s+", " ", text).strip()


def _words(text: str) -> str:
    return " ".join(re.findall(r"\w+", text))


def _same_lemmas(text: str, quote: str) -> bool:
    words = " ".join(lemmas(quote))
    return bool(words) and f" {words} " in f" {' '.join(lemmas(text))} "


def contains(text: str, quote: str) -> bool:
    """Цитата есть в тексте целыми словами: «ПИК» не находится внутри «спикер». Слова сравниваются дословно, знаки
    между ними – нет: модель пропускает кавычки и дефисы («группе черкизово», «денежно кредитной»)."""
    words = _words(quote)
    return bool(words) and f" {words} " in f" {_words(text)} "


def _names_in(company: CompanyProfile, text: str, quote: str) -> bool:
    """В цитате есть имя компании, найденное в самой новости: «победа» из «победы хоккеистов» не подходит. Имя и
    цитата сравниваются по словам: сопоставитель возвращает «hh.ru» как «hh ru»."""
    words = f" {_words(quote)} "
    return any(f" {_words(normalize(fragment))} " in words
               for fragments in matcher_for(company).names.find(text).values() for fragment in fragments)


def check(answer: dict, facts: list[FactRef], item, check_quotes: bool = True,
          company: CompanyProfile | None = None) -> tuple[list[Link], Counter]:
    """Связи из ответа модели, прошедшие проверку, и счетчик отброшенных по причинам."""
    known = {fact.id: fact for fact in facts}
    title, text = news_text(item)
    title_norm, text_norm = normalize(title), normalize(text)
    kept, rejected = [], Counter()
    links = answer.get("links") if isinstance(answer.get("links"), list) else []
    for raw in links:
        if not isinstance(raw, dict):
            rejected["format"] += 1
            continue
        fact = known.get(str(raw.get("fact", "")).strip())
        quote = normalize(str(raw.get("quote", "")).strip(" .,;:\"«»"))
        if fact is None:
            rejected["unknown_fact"] += 1
        elif check_quotes and len(quote) < MIN_QUOTE_CHARS:
            rejected["quote_short"] += 1
        elif check_quotes and not contains(text_norm, quote):
            # те же слова в другой форме («нефть» при «нефти» в тексте) считаются отдельно: это не выдумка модели
            rejected["quote_word_form" if _same_lemmas(text, quote) else "quote_not_found"] += 1
        elif check_quotes and fact.kind == "name" and company is not None and not _names_in(company, text, quote):
            rejected["name_not_in_quote"] += 1
        else:
            kept.append(Link(fact.id, fact.kind, quote, str(raw.get("why", "")), contains(title_norm, quote)))
    return kept, rejected


def link_score(links: list[Link], weights: Weights = Weights()) -> float:
    if all(link.kind == "geo" for link in links):
        return 0.0
    total = 0.0
    for kind in {link.kind for link in links}:
        of_kind = [link for link in links if link.kind == kind]
        bonus = weights.title_bonus if any(link.in_title for link in of_kind) else 1.0
        total += getattr(weights, kind) * bonus
    return total


class LinkRanker:
    """M4 для одной модели. `check_quotes=False` – абляция: связи принимаются без проверки цитат."""

    def __init__(self, client, weights: Weights = Weights(), check_quotes: bool = True, depth: int = 30):
        self.client = client
        self.weights = weights
        self.check_quotes = check_quotes
        self.depth = depth
        self.stats = Counter()
        self.source: dict[str, str] = {}  # откуда кандидат: M3, BM25 или оба
        self.errors_in_row = 0

    def ask(self, company: CompanyProfile, item) -> dict:
        try:
            answer = parse_json(self.client.chat(messages(company, item)))
        except LLMUnavailable:
            self.errors_in_row += 1
            if self.errors_in_row >= MAX_ERRORS_IN_ROW:
                raise
            self.stats["model_errors"] += 1
            return {}
        self.errors_in_row = 0
        return answer

    def judge(self, company: CompanyProfile, item, now: datetime) -> Judgement:
        answer = self.ask(company, item)
        links, rejected = check(answer, profile_facts(company), item, self.check_quotes, company)
        self.stats["news"] += 1
        self.stats["proposed"] += len(links) + sum(rejected.values())
        self.stats["kept"] += len(links)
        self.stats.update({f"rejected_{reason}": count for reason, count in rejected.items()})
        self.stats.update(f"kept_{link.kind}" for link in links)
        published = item.get("published_at") or item.get("fetched_at")
        score = link_score(links, self.weights) * freshness(published, now, self.weights.half_life_hours)
        return Judgement(item["id"], score, links, rejected)

    def candidates(self, company: CompanyProfile, items, now: datetime) -> list:
        profile = [match.news_id for match in rank(company, items, now, k=self.depth)]
        lexical = by_bm25(company, items, now, k=self.depth)
        self.source = {news_id: "both" if news_id in lexical else "m3" for news_id in profile}
        self.source.update({news_id: "bm25" for news_id in lexical if news_id not in self.source})
        by_id = {item["id"]: item for item in items}
        return [by_id[news_id] for news_id in self.source]

    def rank(self, company: CompanyProfile, items, now: datetime, k: int = 10) -> list[Judgement]:
        judged = [self.judge(company, item, now) for item in self.candidates(company, items, now)]
        for j in judged:
            self.stats[f"candidates_{self.source[j.news_id]}"] += 1
            self.stats[f"linked_{self.source[j.news_id]}"] += bool(j.links)
        published = {item["id"]: item.get("published_at") or item.get("fetched_at") or "" for item in items}
        judged = [j for j in judged if j.score > 0]
        judged.sort(key=lambda j: j.news_id)
        judged.sort(key=lambda j: published[j.news_id], reverse=True)
        judged.sort(key=lambda j: j.score, reverse=True)
        return judged[:k]

    def __call__(self, company: CompanyProfile, items, now: datetime, k: int = 10) -> list[str]:
        return [j.news_id for j in self.rank(company, items, now, k)]
