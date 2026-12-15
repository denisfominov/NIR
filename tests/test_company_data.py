from backend.company.load import load_profiles
from backend.config import REPO_ROOT


def test_all_company_profiles_load():
    companies = load_profiles(REPO_ROOT / "data" / "companies")
    assert companies
    for company in companies.values():
        assert company.industry, f"{company.id}: ОКВЭД {company.okved} не относится ни к одной отрасли словаря"
