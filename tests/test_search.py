"""Поиск по словам: существительное «сталь» и глагол «стать» в форме «стали»."""

import re

import pytest

from backend.match.search import CLAUSE, _is_noun, search
from backend.match.text import words

NOUN = ["Производство стали в России упало", "Импорт стали в США в ноябре сократился на 1,7%",
        "Акциз на импорт жидкой стали", "Система из нержавеющей стали с боковым расположением труб",
        "Компания произведет 4 млн тонн стали", "Европейские импортеры стали, алюминия и ферросплавов",
        "Группа договорилась о поставках стали в Турцию",
        "Пошлины на импорт стали и алюминия", "Компания занимается производством стали", "5 млн т стали",
        "Экспорт стали страны сократили на 5%", "Рост цен стали ожидают весной"]
VERB = ["Цены стали расти", "Россияне стали в 3,5 раза чаще смотреть кино", "Низкие цены стали причиной убытков",
        "Причиной стали пошлины", "Поводом для дискуссии стали не только фильмы",
        "Жертвами стихии стали более 60 человек",
        "Одной из ключевых тем переговоров стали условия займа", "В главной номинации стали семь спортсменов",
        "Они стали дороже", "За две недели его стали чаще спрашивать", "Выплаты стали доступны пенсионерам",
        "Лидерами роста стали акции «Северстали»", "Главными причинами кризиса, кроме аварии, стали новые налоги"]


@pytest.mark.parametrize("text, noun", [(text, True) for text in NOUN] + [(text, False) for text in VERB])
def test_noun_is_told_from_the_verb_by_its_neighbours(text, noun):
    place = re.search(r"\bстали\b", text)
    before, after = CLAUSE.split(text[:place.start()])[-1], CLAUSE.split(text[place.end():])[0]
    assert _is_noun(words(before), "стали", words(after)) is noun


def test_steel_prices_are_not_news_about_prices_that_became_something():
    def item(number, title, body=""):
        return {"id": str(number), "title": title, "summary": "", "body": body, "title_ru": None, "summary_ru": None}
    news = [item(1, "Цены на яйца стали расти"), item(2, "Цены на рынке стали снизились"),
            item(3, "Сталь подешевела", "Биржевые цены упали на 3%. Заводы стали сокращать выпуск.")]
    assert {found["id"] for found, *_ in search(news, "цены на сталь")} == {"2", "3"}
    assert [found["id"] for found, *_ in search(news, "выпуск проката")] == []
    assert [found["id"] for found, *_ in search(news, "выпуск проката", any_word=5)] == ["3"]
