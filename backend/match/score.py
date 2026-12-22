"""Балл новости для компании по ее профилю (метод M3) и порядок ленты.

Профиль дает признаки пяти видов, у каждого свой вес:

- `name` – компания названа (название или другое имя из `aliases`);
- `term` – фраза из продуктов, сырья, рынков, покупателей или поставщиков компании;
- `topic` – тема, к которой компания чувствительна по профилю;
- `industry` – отрасль компании по ОКВЭД;
- `geo` – регион работы или страна сбыта.

Регион или страна сами по себе новость не отбирают, только вместе с признаком другого вида. Признак одного вида
считается один раз, даже если совпало несколько фраз: десять упоминаний стали не делают новость в десять раз важнее.
Совпадение в заголовке весит больше, чем в тексте. Итог умножается на свежесть: балл уменьшается вдвое каждые
`half_life_hours`. Вес 0 выключает признак, так устроена абляция.
"""

from dataclasses import dataclass, field, replace
from datetime import datetime
from functools import lru_cache

from backend import factors
from backend.company.schema import CompanyProfile
from backend.match.tags import news_factors, news_text
from backend.match.text import PhraseMatcher, ambiguous

KINDS = ("name", "term", "topic", "industry", "geo")


@dataclass(frozen=True)
class Weights:
    name: float = 3.0
    term: float = 2.0
    topic: float = 1.5
    industry: float = 1.0
    geo: float = 0.5
    title_bonus: float = 1.5
    half_life_hours: float | None = 48.0

    def without(self, kind: str) -> "Weights":
        """Те же веса без одного признака; `freshness` выключает учет возраста новости."""
        if kind == "freshness":
            return replace(self, half_life_hours=None)
        if kind == "title":
            return replace(self, title_bonus=1.0)
        return replace(self, **{kind: 0.0})


@dataclass
class Evidence:
    kind: str
    key: str
    fragments: list[str]
    in_title: bool


@dataclass
class Match:
    news_id: str
    score: float
    evidence: list[Evidence] = field(default_factory=list)


class CompanyMatcher:
    """Признаки одной компании, подготовленные для быстрой проверки многих новостей."""

    def __init__(self, company: CompanyProfile):
        self.company = company
        names = [company.name, *company.aliases]
        self.names = PhraseMatcher({"name": names}, strict=[name for name in names if ambiguous(name)])
        facts = [fact for group in (company.products, company.inputs, company.markets, company.customers,
                                    company.suppliers) for fact in group]
        self.terms = PhraseMatcher({f"term:{fact.value}": fact.terms for fact in facts if fact.terms})
        self.factor_kinds: dict[str, str] = {topic.key: "topic" for topic in company.topics}
        for code in [company.okved, *company.okved_extra]:
            industry = factors.industry_of(code)
            if industry:
                self.factor_kinds.setdefault(factors.industry(industry), "industry")
        for region in {company.region, *company.operating_regions}:
            self.factor_kinds[factors.region(region)] = "geo"
        for country in company.countries:
            self.factor_kinds[factors.country(country)] = "geo"

    def evidence(self, item) -> list[Evidence]:
        title = item.get("title", "")
        title_found = {**self.names.find(title), **self.terms.find(title)}
        text = news_text(item)
        found = [Evidence("name", key, hits, key in title_found) for key, hits in self.names.find(text).items()]
        found += [Evidence("term", key, hits, key in title_found) for key, hits in self.terms.find(text).items()]
        title_factors = news_factors({"title": title})
        for key, hits in news_factors(item).items():
            kind = self.factor_kinds.get(key)
            if kind:
                found.append(Evidence(kind, key, hits, key in title_factors))
        return found


def freshness(published: str | None, now: datetime, half_life_hours: float | None) -> float:
    if half_life_hours is None or not published:
        return 1.0
    age_hours = max((now - datetime.fromisoformat(published)).total_seconds() / 3600, 0.0)
    return 0.5 ** (age_hours / half_life_hours)


def score(matcher: CompanyMatcher, item, now: datetime, weights: Weights = Weights()) -> Match:
    evidence = matcher.evidence(item)
    if all(e.kind == "geo" for e in evidence):
        # регион или страна без связи с делом компании – это не повод показывать новость
        return Match(item["id"], 0.0, evidence)
    total = 0.0
    for kind in KINDS:
        of_kind = [e for e in evidence if e.kind == kind]
        if of_kind:
            bonus = weights.title_bonus if any(e.in_title for e in of_kind) else 1.0
            total += getattr(weights, kind) * bonus
    published = item.get("published_at") or item.get("fetched_at")
    total *= freshness(published, now, weights.half_life_hours)
    return Match(item["id"], total, evidence)


def rank(company: CompanyProfile, items, now: datetime, k: int = 10, weights: Weights = Weights()) -> list[Match]:
    """Первые k новостей с положительным баллом. При равном балле выше более свежая новость, затем по id."""
    matcher = matcher_for(company)
    matches = [m for m in (score(matcher, item, now, weights) for item in items) if m.score > 0]
    published = {item["id"]: item.get("published_at") or item.get("fetched_at") or "" for item in items}
    matches.sort(key=lambda m: m.news_id)
    matches.sort(key=lambda m: published[m.news_id], reverse=True)
    matches.sort(key=lambda m: m.score, reverse=True)
    return matches[:k]


@lru_cache(maxsize=256)
def _matcher(company_json: str) -> CompanyMatcher:
    return CompanyMatcher(CompanyProfile.model_validate_json(company_json))


def matcher_for(company: CompanyProfile) -> CompanyMatcher:
    return _matcher(company.model_dump_json())
