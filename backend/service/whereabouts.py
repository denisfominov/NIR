"""Где в ленте «По профилю» новость, найденная поиском, или на каком шаге сервис ее отсеял.

В готовой ленте не видно того, что в нее не попало. Поиск находит любую новость периода, поэтому рядом с результатом
страница пишет место новости в ленте или причину, по которой ее там нет. По причине понятно, что поправить: добавить
слово в профиль, убрать исключение или отметить новость, если ошиблась модель.
"""

from backend.match.context import DEPTH
from backend.match.tags import news_text
from backend.match.text import PhraseMatcher


def in_feed(page: dict) -> dict[str, str]:
    """{новость: где она} для ленты, собранной `feed.page`. Свернутые новости места не занимают, как и на странице."""
    titles, found, place = {entry["id"]: entry["title"] for entry in page["news"]}, {}, 0
    for entry in page["news"]:
        if entry["market"]:
            where = "В конце ленты: биржевая сводка"
        elif entry["unrelated"]:
            where = "В конце ленты: модель не нашла связи с компанией"
        elif entry["under"] in titles:
            where = f"В ленте под похожей новостью «{titles[entry['under']]}»"
        else:
            place += 1
            where = (f"В ленте на {place}-м месте" if entry["settled"]
                     else "Место в ленте еще не известно: идет проверка")
        found[entry["id"]] = where
    return found


def explain(company, items: list, found: dict, page: dict) -> dict[str, str]:
    """{новость: где она или почему ее нет} для новостей `items`. `found` – все, что нашлось по профилю
    (`feed.build`), `page` – лента, которую из этого собрала `feed.page`."""
    places, worded, unread = in_feed(page), {entry["id"] for entry in found["news"]}, set(page["unread"])
    unwanted = PhraseMatcher({phrase: [phrase] for phrase in company.exclude})
    first = DEPTH if page["first"] else len(page["news"])      # без модели страница получает 200 новостей
    for item in items:
        if item["id"] in places:
            continue
        if words := list(unwanted.find(news_text(item))):
            why = f"в профиле есть исключение «{words[0]}»"
        elif item["id"] in unread:
            why = "модель ее еще не проверила"
        elif item["id"] in page["first"]:
            why = "по смыслу она близка к профилю, но модель не увидела связи с компанией"
        elif item["id"] in worded:
            why = f"слова профиля есть, но баллов меньше, чем у первых {first} новостей"
        else:
            why = "слов профиля в новости нет"
        places[item["id"]] = f"В ленте нет: {why}"
    return {item["id"]: places[item["id"]] for item in items}
