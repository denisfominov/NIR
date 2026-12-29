"""Где в ленте новость, найденная поиском, и почему ее там нет."""
from types import SimpleNamespace

from backend.service.whereabouts import explain, in_feed


def entry(news_id, title="", **marks):
    return {"id": news_id, "title": title, "market": False, "unrelated": False, "under": "", "settled": True} | marks


def item(news_id, title="Новость"):
    return {"id": news_id, "title": title, "summary": "", "body": ""}


def test_folded_news_take_no_place():
    page = {"news": [entry("a", "Цены выросли"), entry("b", under="a"), entry("c", unrelated=True),
                     entry("d", market=True), entry("e"), entry("f", settled=False), entry("g", under="gone")]}
    assert in_feed(page) == {
        "a": "В ленте на 1-м месте", "b": "В ленте под похожей новостью «Цены выросли»",
        "c": "В конце ленты: модель не нашла связи с компанией", "d": "В конце ленты: биржевая сводка",
        "e": "В ленте на 2-м месте", "f": "Место в ленте еще не известно: идет проверка", "g": "В ленте на 4-м месте"}


def test_every_lost_news_has_a_reason():
    company = SimpleNamespace(exclude=["хоккей", "матч"])
    found = {"news": [entry("a"), entry("low")]}
    page = {"news": [entry("a")], "first": ["a", "near", "new"], "unread": ["new"]}
    items = [item("a"), item("low"), item("near"), item("new"), item("other"), item("sport", "Тренер о хоккее")]
    where = explain(company, items, found, page)
    assert where.pop("a") == "В ленте на 1-м месте"
    assert where == {
        "low": "В ленте нет: слова профиля есть, но баллов меньше, чем у первых 100 новостей",
        "near": "В ленте нет: по смыслу она близка к профилю, но модель не увидела связи с компанией",
        "new": "В ленте нет: модель ее еще не проверила", "other": "В ленте нет: слов профиля в новости нет",
        "sport": "В ленте нет: в профиле есть исключение «хоккей»"}
