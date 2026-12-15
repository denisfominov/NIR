import json

import pytest
from pydantic import ValidationError

from backend.company.load import load_profile, load_profiles
from backend.company.schema import CompanyProfile


def profile(**changes):
    data = {
        "id": "steel-plant",
        "name": "Тестовый металлургический завод",
        "aliases": ["ТМЗ"],
        "inn": "1234567890",
        "size": "large",
        "okved": "24.10",
        "region": "Вологодская область",
        "products": [{"value": "горячекатаный прокат", "source": "report"}],
        "inputs": [{"value": "железная руда", "source": "report"}],
        "countries": ["КИТАЙ", "ТУРЦИЯ"],
        "topics": [{"key": "commodities:metals", "reason": "выручка зависит от цен на сталь", "source": "report"}],
        "sources": [{"id": "report", "title": "Годовой отчет за 2025 год", "url": "https://example.org/report.pdf",
                     "accessed": "2026-12-14"}],
    }
    data.update(changes)
    return data


def test_valid_profile_and_its_industry():
    company = CompanyProfile.model_validate(profile())
    assert company.industry == "metals_mining"
    assert company.products[0].source == "report"


@pytest.mark.parametrize("changes", [
    {"okved": "24-10"},
    {"okved_extra": ["2410"]},
    {"region": "Вологда"},
    {"operating_regions": ["Карелия"]},
    {"countries": ["Китай"]},
    {"inn": "12345"},
    {"size": "huge"},
    {"id": "Steel Plant"},
    {"sources": []},
    {"topics": [{"key": "steel", "reason": "нет такой темы", "source": "report"}]},
    {"products": [{"value": "прокат", "source": "website"}]},
    {"unknown_field": 1},
])
def test_invalid_profiles_are_rejected(changes):
    with pytest.raises(ValidationError):
        CompanyProfile.model_validate(profile(**changes))


def test_source_ids_must_be_unique():
    source = profile()["sources"][0]
    with pytest.raises(ValidationError):
        CompanyProfile.model_validate(profile(sources=[source, source]))


def test_source_needs_link():
    bad = dict(profile()["sources"][0], url="report.pdf")
    with pytest.raises(ValidationError):
        CompanyProfile.model_validate(profile(sources=[bad]))


def write(folder, data, name=None):
    path = folder / f"{name or data['id']}.json"
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return path


def test_load_profiles_from_folder(tmp_path):
    write(tmp_path, profile(id="b-company"))
    write(tmp_path, profile(id="a-company"))
    (tmp_path / "notes.txt").write_text("не профиль")
    companies = load_profiles(tmp_path)
    assert list(companies) == ["a-company", "b-company"]


def test_file_name_must_match_id(tmp_path):
    path = write(tmp_path, profile(), name="other-name")
    with pytest.raises(ValueError, match="не совпадает"):
        load_profile(path)


def test_companies_dir_from_settings(monkeypatch, tmp_path):
    from backend.config import get_settings

    (tmp_path / "companies").mkdir()
    write(tmp_path / "companies", profile())
    monkeypatch.setenv("COMPANY_DATA_DIR", str(tmp_path))
    get_settings.cache_clear()
    try:
        assert list(load_profiles()) == ["steel-plant"]
    finally:
        get_settings.cache_clear()
