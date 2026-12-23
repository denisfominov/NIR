from backend.match.tags import news_factors, news_text, text_factors
from backend.match.text import PhraseMatcher, lemma, lemmas


def test_lemmas_ignore_case_and_yo():
    assert lemmas("Цены на СТАЛЬ") == ("цена", "на", "сталь")
    assert lemma("ёлки") == "елка"


def test_phrase_found_in_another_form():
    matcher = PhraseMatcher({"steel_price": ["цена на сталь"]})
    assert matcher.find("Ценами на сталь недовольны") == {"steel_price": ["ценами на сталь"]}


def test_phrase_needs_all_words_in_order():
    matcher = PhraseMatcher({"steel_price": ["цена на сталь"]})
    assert matcher.find("Сталь и цена") == {}


def test_fragment_listed_once_and_keys_share_words():
    matcher = PhraseMatcher({"a": ["руда"], "b": ["железная руда", "руда"]})
    found = matcher.find("Руда, руда и железная руда")
    assert found["a"] == ["руда"]
    assert found["b"] == ["руда", "железная руда"]
    assert len(matcher) == 3


def test_empty_phrases_are_skipped():
    assert len(PhraseMatcher({"x": ["", "!!"]})) == 0


def test_vocabulary_factors_use_profile_keys():
    found = text_factors("Банк России сохранил ключевую ставку, экспорт стали в Турцию вырос")
    assert "key_rate" in found
    assert "country:ТУРЦИЯ" in found
    assert "industry:metals_mining" in found


def test_branch_is_narrower_than_industry():
    found = text_factors("Поезда в декабре опаздывали, железная дорога извинилась")
    assert "industry:transport_logistics" in found and "branch:freight" in found
    assert "branch:aviation" not in found


def test_editorial_office_is_not_the_place_of_event():
    item = {"title": "Глава ООН выступил", "body": "Москва. 15 декабря. INTERFAX.RU - Глава ООН выступил."}
    assert "region:Москва" not in news_factors(item)
    assert "region:Москва" in news_factors({"title": "Москва закупит трамваи"})
    assert "country:БЕЛАРУСЬ" not in news_factors({"title": "", "body": "15 декабря, Минск /БЕЛТА/. Саммит начался."})


def test_region_factor():
    assert "region:Вологодская область" in text_factors("В Вологодской области открыли завод")


def test_news_text_joins_title_summary_and_body():
    item = {"title": "Заголовок", "summary": "", "body": "Ключевая ставка снижена"}
    assert news_text(item) == "Заголовок\nКлючевая ставка снижена"
    assert "key_rate" in news_factors(item)
