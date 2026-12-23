import pytest

from backend import factors
from backend.vocabulary import SECTIONS, load


def test_sections_present():
    assert set(SECTIONS) <= load().keys()


def test_every_topic_has_name_description_and_words():
    for key, entry in load()["topics"].items():
        assert entry["name"] and entry["description"] and entry["words"], key


def test_company_macro_factors_are_vocabulary_topics():
    constants = {value for name, value in vars(factors).items() if name.isupper() and isinstance(value, str)}
    assert constants <= load()["topics"].keys()


def test_factor_descriptions_come_from_vocabulary():
    assert factors.MACRO == {key: entry["description"] for key, entry in load()["topics"].items()}


@pytest.mark.parametrize("code, industry", [
    ("46.71", "oil_gas"), ("46.90", "trade"), ("46.62", "manufacturing"), ("71.12", "construction_realty"),
    ("71.20", "business_services"),
    ("14.12", "light_industry"), ("06.10", "oil_gas"), (None, None), ("99.00", None),
])
def test_industry_by_longest_okved_prefix(code, industry):
    assert factors.industry_of(code) == industry


@pytest.mark.parametrize("code, branch", [
    ("46.62", "machinery"), ("47.11", "retail"), ("51.10", "aviation"), ("50.20", "shipping"), ("24.10.3", "steel"),
    ("24.45", "nonferrous"), ("61.20", "telecom"), ("06.10", None), (None, None),
])
def test_branch_by_okved(code, branch):
    assert factors.branch_of(code) == branch


def test_industry_factors_are_topics():
    topics = load()["topics"]
    for key, entry in load()["industries"].items():
        assert entry["factors"] and set(entry["factors"]) <= topics.keys(), key


def test_industry_words_have_no_company_names():
    # название компании ищется по ее профилю, иначе новость об одной компании попадала бы в отрасль всех остальных
    companies = {"газпром", "лукойл", "северсталь", "норникель", "магнит", "x5", "яндекс", "камаз", "русгидро",
                 "сбербанк"}
    for key, entry in load()["industries"].items():
        assert not companies & set(entry["words"]), key


def test_no_ambiguous_steel_word():
    # «прокат» без уточнения – это и прокат стали, и прокат фильмов
    assert "прокат" not in load()["industries"]["metals_mining"]["words"]
    assert "прокат" not in load()["topics"]["commodities:metals"]["words"]
