"""Балл новости для компании по ее профилю (метод M3) и порядок ленты.

Профиль дает признаки пяти видов, у каждого свой вес:

- `name` – компания названа (название или другое имя из `aliases`);
- `term` – фраза из продуктов, сырья, рынков, покупателей или поставщиков компании, в сервисе еще конкурент (в профилях
  эксперимента конкурентов нет);
- `topic` – тема, к которой компания чувствительна по профилю;
- `industry` – подотрасль компании по ОКВЭД (авиация, розница, сталь), а если ее нет в словаре – отрасль;
- `geo` – регион работы или страна сбыта.

Регион, страна и тема «регулирование» сами по себе новость не отбирают, только вместе с признаком другого вида:
Москва и Госдума есть в новостях о чем угодно. Признак одного вида считается один раз, даже если совпало несколько
фраз: десять упоминаний стали не делают новость в десять раз важнее. Совпадение в заголовке весит больше, чем в
тексте. Итог умножается на свежесть: балл уменьшается вдвое каждые `half_life_hours`. Вес 0 выключает признак, так
устроена абляция.

Совпадение слов не гарантирует, что новость о делах компании, поэтому есть сомнения (`CompanyMatcher.doubts`): событие
в чужой стране и происшествие, война или спорт в заголовке. Каждое умножает балл на `doubt`.
"""

from dataclasses import dataclass, field, replace
from datetime import datetime
from functools import lru_cache

from backend import factors
from backend.company.schema import CompanyProfile
from backend.match.tags import ASIDE, HOME, news_factors, news_text, published
from backend.match.text import PhraseMatcher, ambiguous

KINDS = ("name", "term", "topic", "industry", "geo")
CONTEXT_TOPICS = {factors.REGULATION}  # темы, которые отбирают новость только вместе с другим признаком
FOREIGN, INCIDENT = "событие в другой стране", "происшествие, война или спорт"


@dataclass(frozen=True)
class Weights:
    name: float = 3.0
    term: float = 2.0
    topic: float = 1.5
    industry: float = 1.0
    geo: float = 0.5
    title_bonus: float = 1.5
    half_life_hours: float | None = 48.0
    doubt: float = 0.5

    def without(self, kind: str) -> "Weights":
        """Те же веса без одного признака; `freshness` выключает учет возраста новости, `doubt` – сомнения."""
        if kind == "freshness":
            return replace(self, half_life_hours=None)
        if kind == "title":
            return replace(self, title_bonus=1.0)
        if kind == "doubt":
            return replace(self, doubt=1.0)
        return replace(self, **{kind: 0.0})


@dataclass
class Evidence:
    kind: str
    key: str
    fragments: list[str]
    in_title: bool

    @property
    def context(self) -> bool:
        """Признак, который отбирает новость только вместе с другим: регион, страна, общая тема."""
        return self.kind == "geo" or self.key in CONTEXT_TOPICS


@dataclass
class Match:
    news_id: str
    score: float
    evidence: list[Evidence] = field(default_factory=list)
    doubts: list[str] = field(default_factory=list)


class CompanyMatcher:
    """Признаки одной компании, подготовленные для быстрой проверки многих новостей. `narrow=False` – абляция:
    вместо подотрасли берется вся отрасль."""

    def __init__(self, company: CompanyProfile, narrow: bool = True):
        self.company = company
        names = [company.name, *company.aliases]
        self.names = PhraseMatcher({"name": names}, strict=[name for name in names if ambiguous(name)])
        facts = [fact for group in (company.products, company.inputs, company.markets, company.customers,
                                    company.suppliers) for fact in group]
        rivals = {f"rival:{fact.value}": fact.terms for fact in company.competitors or []}
        self.terms = PhraseMatcher({f"term:{fact.value}": fact.terms for fact in facts if fact.terms} | rivals,
                                   strict=[name for names in rivals.values() for name in names if ambiguous(name)])
        self.factor_kinds: dict[str, str] = {topic.key: "topic" for topic in company.topics}
        fields = [factors.field_of(code, narrow) for code in [company.okved, *company.okved_extra]]
        self.factor_kinds.update({key: "industry" for key in fields if key})
        for region in {company.region, *company.operating_regions} - {""}:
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

    def rivals(self, item) -> list[str]:
        """Конкуренты, названные в новости."""
        return [key.removeprefix("rival:") for key in self.terms.find(news_text(item)) if key.startswith("rival:")]

    def doubts(self, item, named: bool) -> list[str]:
        """Почему новость с признаками профиля может быть не о делах компании. Если компания названа, сомнений нет.
        Новость о мировых ценах на сырье компании не считается чужой, какие бы страны в ней ни упоминались."""
        if named:
            return []
        found, title = news_factors(item), news_factors({"title": item.get("title", "")})
        countries = {key for key in found if key.startswith("country:")}
        at_home = HOME in found or any(key.startswith("region:") for key in found)
        prices = any(key.startswith("commodities:") and key in self.factor_kinds for key in title)
        doubts = []
        if countries and not at_home and not countries & self.factor_kinds.keys() \
                and not (prices and not countries & title.keys()):
            doubts.append(FOREIGN)
        if ASIDE in title:
            doubts.append(INCIDENT)
        return doubts


def freshness(moment: str, now: datetime, half_life_hours: float | None) -> float:
    if half_life_hours is None or not moment:
        return 1.0
    age_hours = max((now - datetime.fromisoformat(moment)).total_seconds() / 3600, 0.0)
    return 0.5 ** (age_hours / half_life_hours)


def score(matcher: CompanyMatcher, item, now: datetime, weights: Weights = Weights()) -> Match:
    evidence = matcher.evidence(item)
    if all(e.context for e in evidence):
        # регион, страна или закон без связи с делом компании – это не повод показывать новость
        return Match(item["id"], 0.0, evidence)
    total = 0.0
    for kind in KINDS:
        of_kind = [e for e in evidence if e.kind == kind]
        if of_kind:
            bonus = weights.title_bonus if any(e.in_title for e in of_kind) else 1.0
            total += getattr(weights, kind) * bonus
    doubts = matcher.doubts(item, any(e.kind == "name" for e in evidence))
    fresh = freshness(published(item), now, weights.half_life_hours)
    total *= fresh * weights.doubt ** len(doubts)
    return Match(item["id"], total, evidence, doubts)


def rank(company: CompanyProfile, items, now: datetime, k: int = 10, weights: Weights = Weights(),
         narrow: bool = True) -> list[Match]:
    """Первые k новостей с положительным баллом. При равном балле выше более свежая новость, затем по id."""
    matcher = matcher_for(company, narrow)
    matches = [m for m in (score(matcher, item, now, weights) for item in items) if m.score > 0]
    moments = {item["id"]: published(item) for item in items}
    matches.sort(key=lambda m: m.news_id)
    matches.sort(key=lambda m: moments[m.news_id], reverse=True)
    matches.sort(key=lambda m: m.score, reverse=True)
    return matches[:k]


@lru_cache(maxsize=256)
def _matcher(company_json: str, narrow: bool) -> CompanyMatcher:
    return CompanyMatcher(CompanyProfile.model_validate_json(company_json), narrow)


def matcher_for(company: CompanyProfile, narrow: bool = True) -> CompanyMatcher:
    return _matcher(company.model_dump_json(), narrow)
