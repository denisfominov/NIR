"""Изменение курса рубля: что видно по заголовку и чем оно обернется для экспортера и импортера."""
import pytest

from backend.company.schema import USUAL, CompanyProfile
from backend.llm.client import OffClient
from backend.match import impact, ruble


def company(*topics, reason="расчеты в валюте"):
    return CompanyProfile.model_validate({
        "id": "c", "name": "Тест", "size": "large", "okved": "20.15", "region": "Москва", "description": "Завод.",
        "topics": [{"key": key, "reason": reason, "source": "s"} for key in topics],
        "sources": [{"id": "s", "title": "Отчет", "url": "https://example.org", "accessed": "2026-12-14"}]})


def news(title):
    return {"id": "a", "title": title, "summary": "", "published_at": "2026-12-15T20:00:00+00:00"}


@pytest.mark.parametrize("title, way", [
    ("ЦБ повысил официальный курс доллара на 15 декабря до 83,4818 рубля", 1),
    ("Доллар и юань подорожали, российский рубль подешевел на торгах 14 декабря", 1),
    ("Официальный курс евро стал ниже уровня 88 рублей", -1),
    ("Рубль растет ко всем основным валютам. ЦБ установил официальные курсы на 18 декабря", -1),
    ("Рубль уступил доллару, но укрепился к евро", 0),
    ("Аналитики ожидают, что рубль подешевеет", 0),
    ("ЦБ оставил официальный курс доллара на 16 декабря выше 83 рублей", 0),
    ("Курс доллара к юаню опустился ниже 6,65 юаня", 0),
    ("Белорусский рубль ослаб к основным валютам", 0),
    ("ЦБ Казахстана повысил официальный курс доллара", 0),
    ("Доля рубля в расчетах с Европой выросла", 0)])
def test_way_of_the_ruble(title, way):
    assert ruble.move(title)[0] == way


@pytest.mark.parametrize("topics, title, kind", [
    (("fx", "export"), "Рубль ослаб к доллару", "opportunity"),
    (("fx", "commodities:gold"), "Рубль укрепился к доллару", "risk"),
    (("fx", "foreign_trade"), "Рубль ослаб к доллару", "risk"),
    (("fx", "foreign_trade"), "Рубль укрепился к доллару", "opportunity")])
def test_side_follows_from_the_profile(topics, title, kind):
    found = impact.assess(OffClient(), company(*topics), news(title))          # модель не нужна
    side = found["gain" if kind == "opportunity" else "loss"]
    assert found["kind"] == kind and side["quote"] in title and side["fact"].startswith("тема: Курс рубля")
    assert [step["side"] for step in found["do"]] == ["gain" if kind == "opportunity" else "loss"]
    assert found == impact.known(OffClient(), company(*topics), news(title))


def test_typical_topics_do_not_tell_the_role():
    assert ruble.effect(company("fx", "export", reason=USUAL), news("Рубль ослаб к доллару")) is None
    assert ruble.effect(company("export"), news("Рубль ослаб к доллару")) is None
