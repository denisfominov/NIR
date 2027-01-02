"""Разбор влияния: что из ответа модели принимается, а что отбрасывается."""
import json

import pytest

from backend.company.schema import CompanyProfile, Fact
from backend.match import impact
from backend.match.links import PART, news_parts
from backend.match.quotes import confirmed

COMPANY = CompanyProfile.model_validate({
    "id": "tools", "name": "Тестстанок", "size": "large", "okved": "28.41", "region": "Москва",
    "description": "Продает станки в 12 городах.",
    "products": [{"value": "токарные станки", "source": "s", "terms": ["токарный станок"]}],
    "sources": [{"id": "s", "title": "Отчет", "url": "https://example.org", "accessed": "2026-12-14"}],
})
NEWS = {"id": "a", "title": "Завод закупит токарные станки", "summary": "Сумма контракта – 300 млн рублей.",
        "published_at": "2026-12-15T20:00:00+00:00"}
TEXT = f"{NEWS['title']}\n{NEWS['summary']}"
GAIN = {"fact": "p1", "how": "Завод купит станки у дилеров", "if": "если тендер открытый",
        "quote": "закупит токарные станки"}


def study(company=COMPANY, **answer):
    return impact.checked(json.dumps({"strength": 2, "term": "месяцы", "type": "сделки", **answer}), company, TEXT)


def test_both_sides_are_kept():
    loss = {"fact": "p1", "how": "Контракт уйдет другому на 300 млн", "quote": "сумма контракта"}
    found = study(gain=GAIN, loss=loss, sense="заказ на станки")
    assert (found["kind"], found["strength"], found["type"], found["dropped"]) == ("both", 2, "сделки", 0)
    assert found["gain"] == {"how": GAIN["how"], "if": "тендер открытый", "quote": GAIN["quote"],
                             "fact": "продукт: токарные станки"}


@pytest.mark.parametrize("change", [
    {"fact": "p9"},                                            # такого факта в профиле нет
    {"quote": "закупит фрезерные станки"},                     # таких слов в новости нет
    {"how": "Компания заработает 45 млн"},                     # такого числа нет ни в новости, ни в профиле
    {"how": ""}])
def test_groundless_conclusion_is_dropped(change):
    found = study(gain=GAIN | change)
    assert (found["kind"], found["strength"], found["gain"], found["dropped"]) == ("none", 0, None, 1)


def test_quote_in_another_form_is_replaced_by_the_text_of_the_news():
    assert study(gain=GAIN | {"quote": "закупят токарный станок"})["gain"]["quote"] == "закупит токарные станки"


def test_long_article_is_read_to_the_end():
    class Model:
        def chat(self, messages):
            found = "купит токарные станки у дилеров" in messages[1]["content"]
            return json.dumps({"strength": 3 if found else 1, "gain": GAIN | {
                "quote": "купит токарные станки у дилеров" if found else NEWS["title"]}})
    text = "\n".join(["Завод рассказал об итогах года."] * 300 + ["В январе он купит токарные станки у дилеров."])
    item = NEWS | {"body": text[:1500], "full": text}
    parts = news_parts(item)
    assert len(parts) == 3 and all(part.startswith(NEWS["title"]) and len(part) <= PART for part in parts)
    assert sum(part.count("Завод рассказал") for part in parts) == 300          # ни один абзац не потерян
    assert impact.ask(Model(), COMPANY, item)["gain"]["quote"] == "купит токарные станки у дилеров"
    assert news_parts(NEWS) == [TEXT]


def test_no_influence_without_strength():
    assert study(gain=GAIN, strength=0)["kind"] == "none" and study(gain=GAIN, strength="2")["kind"] == "none"
    assert impact.checked("не JSON", COMPANY, TEXT)["kind"] == "none"


def test_ready_answer_is_taken_without_the_model():
    class Known:
        def known(self, messages):
            return json.dumps({"strength": 2, "gain": GAIN}) if NEWS["title"] in messages[1]["content"] else None
    assert impact.known(Known(), COMPANY, NEWS)["kind"] == "opportunity"
    assert impact.known(Known(), COMPANY, NEWS | {"title": "Другая новость"}) is None


def test_competitors_are_facts_too():
    company = COMPANY.model_copy(update={"competitors": [Fact(value="Пумори", source="s", terms=["Пумори"])]})
    assert "k1 – конкурент: Пумори" in impact.messages(company, NEWS, TEXT)[1]["content"]
    assert study(company, loss=GAIN | {"fact": "k1"})["loss"]["fact"] == "конкурент: Пумори"


def test_quote_may_skip_words_but_not_a_negation():
    text = "Годовая инфляция в России на 14 декабря ускорилась до 7,78%. Завод не будет поднимать цены на удобрения."
    assert confirmed(text, "Годовая инфляция ускорилась до 7,78%") == text[:text.index("%")]
    assert not confirmed(text, "Завод будет поднимать цены")                          # пропущено «не»
    assert not confirmed(text, "Годовая инфляция ускорилась до 14,78%")               # такого числа нет
    assert not confirmed(text, "инфляция ускорилась. Завод будет поднимать цены")     # слова из двух предложений
    assert not confirmed("Цены на молоко в ноябре выросли, а на мясо упали", "цены в ноябре упали")
