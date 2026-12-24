import json
from datetime import datetime, timezone

import pytest

from backend.company.schema import CompanyProfile
from backend.llm.client import LLMUnavailable
from backend.match.links import LinkRanker, check, link_score, messages, normalize, profile_facts
from backend.match.score import Weights

NOW = datetime(2026, 12, 16, tzinfo=timezone.utc)

COMPANY = CompanyProfile.model_validate({
    "id": "fert", "name": "Тестагро", "aliases": ["ПАО «Тестагро»"], "size": "large", "okved": "20.15",
    "region": "Москва", "description": "Производитель удобрений", "countries": ["ИНДИЯ"],
    "products": [{"value": "фосфорные удобрения", "source": "s", "terms": ["фосфорные удобрения"]}],
    "inputs": [{"value": "аммиак", "source": "s", "terms": ["аммиак"]}],
    "topics": [{"key": "fx", "reason": "экспортер", "source": "s"}],
    "sources": [{"id": "s", "title": "Отчет", "url": "https://example.org", "accessed": "2026-12-14"}],
})

ITEM = {"id": "n1", "title": "Цены на «фосфорные удобрения» выросли",
        "summary": "Индия закупит больше удобрений. Аммиак подешевел на 5%.",
        "published_at": "2026-12-16T00:00:00+00:00"}


class FakeModel:
    model = "fake"

    def __init__(self, answers):
        self.answers = answers
        self.asked = []

    def chat(self, messages):
        self.asked.append(messages)
        news = messages[1]["content"].split("Новость:\n", 1)[1]
        return json.dumps(self.answers.get(news.split("\n")[0], {"links": []}), ensure_ascii=False)


def test_fact_ids_are_unique_and_short():
    ids = [fact.id for fact in profile_facts(COMPANY)]
    assert ids == ["n1", "o1", "p1", "r1", "t1", "g1", "g2"]


def test_prompt_contains_facts_and_news():
    system, user = messages(COMPANY, ITEM)
    assert "цитат" in system["content"]
    assert "p1 – продукт: фосфорные удобрения" in user["content"] and ITEM["title"] in user["content"]


def test_normalize_quotes_case_and_spaces():
    assert normalize("«Фосфорные»  удобрения — Ёмкость") == '"фосфорные" удобрения - емкость'


def test_check_keeps_verified_links_and_counts_rejected():
    answer = {"links": [
        {"fact": "p1", "quote": "фосфорные удобрения", "why": "цена продукта"},
        {"fact": "r1", "quote": "Аммиак подешевел на 5%."},
        {"fact": "p1", "quote": "удобрения подорожали вдвое"},   # такой цитаты в новости нет
        {"fact": "x9", "quote": "Индия закупит"},                  # такого факта нет
        {"fact": "p1", "quote": "на"},                             # короче трех букв
        "мусор",
    ]}
    kept, rejected = check(answer, profile_facts(COMPANY), ITEM)
    assert [(link.fact, link.in_title) for link in kept] == [("p1", True), ("r1", False)]
    assert rejected == {"quote_not_found": 1, "quote_short": 1, "unknown_fact": 1, "format": 1}
    kept, rejected = check(answer, profile_facts(COMPANY), ITEM, check_quotes=False)
    assert len(kept) == 4 and rejected == {"unknown_fact": 1, "format": 1}


def test_quote_must_be_whole_words():
    item = {"id": "n", "title": "ПИК начал продажи", "summary": "Спикер рынка ждет простой."}
    answer = {"links": [{"fact": "n1", "quote": "ПИК"}, {"fact": "p1", "quote": "пикер"},
                        {"fact": "r1", "quote": "рост"}]}
    kept, rejected = check(answer, profile_facts(COMPANY), item)
    assert [(link.quote, link.in_title) for link in kept] == [("пик", True)]
    assert rejected == {"quote_not_found": 2}


def test_company_link_needs_company_name_in_quote():
    item = {"id": "n", "title": "Акции ПАО «Тестагро» выросли", "summary": "Рынок удобрений растет."}
    answer = {"links": [{"fact": "n1", "quote": "ПАО «Тестагро»"}, {"fact": "n1", "quote": "Рынок удобрений"}]}
    kept, rejected = check(answer, profile_facts(COMPANY), item, company=COMPANY)
    assert [link.quote for link in kept] == ['пао "тестагро'] and rejected == {"name_not_in_quote": 1}
    kept, _ = check(answer, profile_facts(COMPANY), item, check_quotes=False, company=COMPANY)
    assert len(kept) == 2


def test_quote_may_drop_punctuation_but_not_change_word_forms():
    item = {"id": "n", "title": "Сделка группы «Тестагро»", "summary": "Денежно-кредитная политика ЦБ жесткая."}
    answer = {"links": [{"fact": "n1", "quote": "группы Тестагро"},
                        {"fact": "r1", "quote": "денежно кредитная политика"},
                        {"fact": "r1", "quote": "денежно-кредитной политики"}]}
    kept, rejected = check(answer, profile_facts(COMPANY), item, company=COMPANY)
    assert [link.quote for link in kept] == ["группы тестагро", "денежно кредитная политика"]
    assert rejected == {"quote_word_form": 1} and kept[0].in_title


def test_company_name_with_punctuation_is_found_in_quote():
    site = COMPANY.model_copy(update={"name": "Тестагро", "aliases": ["hh.ru"]})
    item = {"id": "n", "title": "Зарплаты растут", "summary": "По данным hh.ru, вакансий стало больше."}
    kept, rejected = check({"links": [{"fact": "n1", "quote": "По данным hh.ru"}]}, profile_facts(site), item,
                           company=site)
    assert len(kept) == 1 and not rejected


def test_link_score_counts_kind_once_and_ignores_geo_alone():
    kept, _ = check({"links": [{"fact": "g2", "quote": "Индия закупит"}]}, profile_facts(COMPANY), ITEM)
    assert link_score(kept) == 0.0
    kept, _ = check({"links": [{"fact": "p1", "quote": "фосфорные удобрения"},
                               {"fact": "r1", "quote": "Аммиак подешевел"},
                               {"fact": "g2", "quote": "Индия закупит"}]}, profile_facts(COMPANY), ITEM)
    assert link_score(kept) == 2.0 * 1.5 + 0.5


def test_model_links_are_scored_by_the_rules_of_m3():
    """Общая тема без других связей не отбирает новость, событие в чужой стране стоит вдвое дешевле. Если компания
    названа, сомнений нет."""
    regulation = COMPANY.topics[0].model_copy(update={"key": "regulation"})
    company = COMPANY.model_copy(update={"topics": [*COMPANY.topics, regulation]})
    links = {"links": [{"fact": "t2", "quote": "Закон"}]}
    law = {"id": "law", "title": "Закон о рекламе принят", "summary": "", "published_at": ITEM["published_at"]}
    assert LinkRanker(FakeModel({law["title"]: links})).judge(company, law, NOW).score == 0.0

    def ball(title, *facts, **options):
        item = {"id": "n", "title": title, "summary": "", "published_at": ITEM["published_at"]}
        answer = {"links": [{"fact": fact, "quote": quote} for fact, quote in facts]}
        return LinkRanker(FakeModel({title: answer}), **options).judge(COMPANY, item, NOW).score

    product, name = ("p1", "фосфорные удобрения"), ("n1", "Тестагро")
    at_home, abroad = "В России дорожают фосфорные удобрения", "В Бразилии дорожают фосфорные удобрения"
    assert ball(at_home, product) == 3.0 and ball(abroad, product) == 1.5
    assert ball(abroad, product, weights=Weights().without("doubt")) == 3.0
    assert ball("Тестагро везет фосфорные удобрения в Бразилию", product, name) == 7.5


def test_ranker_asks_only_candidates_and_drops_unlinked_news():
    items = [ITEM,
             {"id": "n2", "title": "Аммиак в порту", "summary": "Отгрузки выросли.",
              "published_at": "2026-12-15T00:00:00+00:00"},
             {"id": "n3", "title": "Погода на выходные", "summary": "Будет снег.",
              "published_at": "2026-12-16T00:00:00+00:00"}]
    model = FakeModel({ITEM["title"]: {"links": [{"fact": "p1", "quote": "фосфорные удобрения"}]},
                       "Аммиак в порту": {"links": [{"fact": "r1", "quote": "аммиак закончился"}]}})
    ranker = LinkRanker(model)
    assert ranker(COMPANY, items, NOW) == ["n1"]
    asked = {m[1]["content"].split("Новость:\n", 1)[1].split("\n")[0] for m in model.asked}
    assert asked == {ITEM["title"], "Аммиак в порту"}     # прогноз погоды не нашел ни M3, ни BM25
    assert ranker.stats["proposed"] == 2 and ranker.stats["kept"] == 1
    assert ranker.stats["rejected_quote_not_found"] == 1
    assert LinkRanker(model, check_quotes=False)(COMPANY, items, NOW) == ["n1", "n2"]


class BrokenModel:
    model = "broken"

    def __init__(self, fail_titles):
        self.fail_titles = fail_titles

    def chat(self, messages):
        if messages[1]["content"].split("Новость:\n", 1)[1].split("\n")[0] in self.fail_titles:
            raise LLMUnavailable("500")
        return '{"links": [{"fact": "p1", "quote": "фосфорные удобрения"}]}'


def test_single_server_error_skips_news_and_many_stop_the_run():
    ranker = LinkRanker(BrokenModel({"Аммиак в порту"}))
    items = [ITEM, {"id": "n2", "title": "Аммиак в порту", "summary": "", "published_at": ITEM["published_at"]}]
    assert ranker(COMPANY, items, NOW) == ["n1"] and ranker.stats["model_errors"] == 1
    down = LinkRanker(BrokenModel({"a", "b", "c"}))
    assert down.ask(COMPANY, {"title": "a"}) == {} and down.ask(COMPANY, {"title": "b"}) == {}
    with pytest.raises(LLMUnavailable):
        down.ask(COMPANY, {"title": "c"})


def test_common_word_name_needs_a_proper_name_in_the_news():
    airline = COMPANY.model_copy(update={"name": "Победа", "aliases": []})
    answer = {"links": [{"fact": "n1", "quote": "победу"}]}
    sport = {"id": "s", "title": "Хоккеисты отметили победу", "summary": "", "published_at": ITEM["published_at"]}
    kept, rejected = check(answer, profile_facts(airline), sport, company=airline)
    assert kept == [] and rejected == {"name_not_in_quote": 1}
    flight = {**sport, "title": "Авиакомпания «Победа» открыла рейсы"}
    kept, _ = check({"links": [{"fact": "n1", "quote": "«Победа»"}]}, profile_facts(airline), flight, company=airline)
    assert [link.quote for link in kept] == ['победа']


def test_refined_check_takes_other_word_forms_and_title_facts():
    item = {**ITEM, "title": "Фосфорные удобрения дорожают", "body": "Цены «фосфорных удобрений» и курс выросли."}
    answer = {"links": [{"fact": "r1", "quote": "аммиака подешевели"}, {"fact": "t1", "quote": "курсы выросли"},
                        {"fact": "t1", "quote": "курс доллара вырос"}, {"fact": "n1", "quote": "фосфорным удобрениям"},
                        {"fact": "p1", "quote": "цены фосфорных удобрений"}]}
    strict, rejected = check(answer, profile_facts(COMPANY), item, company=COMPANY)
    assert [(link.fact, link.in_title) for link in strict] == [("p1", False)] and rejected["quote_word_form"] == 3
    links, rejected = check(answer, profile_facts(COMPANY), item, company=COMPANY, refined=True)
    # в связи остается фрагмент новости, а не слова модели; имени компании другая форма не положена
    assert [(link.fact, link.quote, link.in_title) for link in links] == [
        ("r1", "аммиак подешевел", False), ("t1", "курс выросли", False), ("p1", "цены фосфорных удобрений", True)]
    assert rejected == {"quote_not_found": 1, "quote_word_form": 1}
