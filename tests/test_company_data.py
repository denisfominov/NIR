from backend.company.load import load_profiles
from backend.config import REPO_ROOT


def test_all_company_profiles_load():
    companies = load_profiles(REPO_ROOT / "data" / "companies")
    assert companies
    for company in companies.values():
        assert company.industry, f"{company.id}: ОКВЭД {company.okved} не относится ни к одной отрасли словаря"


def test_search_terms_are_not_bare_country_names():
    # страна в terms обходит правило «география сама по себе не отбирает новость»
    from backend import vocabulary
    countries = {name.lower() for name in vocabulary.load()["countries"]}
    for company in load_profiles(REPO_ROOT / "data" / "companies").values():
        for group in (company.products, company.inputs, company.markets, company.customers, company.suppliers):
            for fact in group:
                assert not countries & {term.lower() for term in fact.terms}, (company.id, fact.terms)
