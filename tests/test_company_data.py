from datetime import datetime, timezone

from backend import vocabulary
from backend.company.load import load_profiles
from backend.config import REPO_ROOT
from backend.match.score import matcher_for, score


def test_all_company_profiles_load():
    companies = load_profiles(REPO_ROOT / "data" / "companies")
    assert companies
    for company in companies.values():
        assert company.industry, f"{company.id}: ОКВЭД {company.okved} не относится ни к одной отрасли словаря"


def test_search_terms_are_not_country_names_or_common_words():
    # страна в terms обходит правило «география сама по себе не отбирает новость», а «выручка» есть у любой компании
    countries = {name.lower() for name in vocabulary.load()["countries"]}
    common = {"выручка", "прибыль", "продажи", "компания", "рынок", "спрос", "цены", "производство", "акции"}
    stranger = {"id": "1", "title": "Производитель кроссовок не достиг прогнозов по прибыли и выручке",
                "summary": "Компания объяснила это падением продаж на ключевых рынках.", "published_at": ""}
    for company in load_profiles(REPO_ROOT / "data" / "companies").values():
        for group in (company.products, company.inputs, company.markets, company.customers, company.suppliers):
            for fact in group:
                assert not (countries | common) & {term.lower() for term in fact.terms}, (company.id, fact.terms)
        assert score(matcher_for(company), stranger, datetime.now(timezone.utc)).score == 0, company.id
