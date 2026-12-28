"""Разбор отметок: почему новость получила такую оценку и что исправить в профиле.

Причину знает только пользователь, поэтому после «неважно» страница предлагает назвать ее одним нажатием (`REASONS`). От
причины зависит, веса каких фактов меняет отметка, см. `feedback.fact_weights`. Если причина не названа, сервис
предполагает ее по тому, что известно о новости: какие слова профиля ее привели, стоят ли они в заголовке и какую
ступень связи поставила модель. Языковая модель для этого не нужна, предположение можно проверить по тем же данным.

По всем отметкам считается, какие новости приводит каждый факт. Факт, который приводит только неважные, стоит уточнить
или убрать.
"""

import json
from collections import defaultdict

from backend.company import store
from backend.match.context import ALIEN
from backend.match.score import matcher_for
from backend.service import check, feed, feedback

REASONS = {"sense": "слово стоит в другом смысле", "general": "слишком общая", "market": "не наш рынок или регион",
           "known": "уже известно"}
ENOUGH = 2                 # по одной отметке о факте судить рано


def _facts(company, item) -> dict[str, dict]:
    """{ключ факта: его название, слова новости и стоят ли они в заголовке}."""
    return {feed._fact_key(e): {"name": feed.plain(feed._reason(e)), "words": e.fragments, "title": e.in_title}
            for e in matcher_for(store.with_competitors(company)).evidence(item)}


def _quoted(words: list[str]) -> str:
    return f"«{'», «'.join(words)}»"


def _told(facts: list[dict]) -> str:
    return ", ".join(f"{feed._short(fact['name'], 60)} ({_quoted(fact['words'][:2])})" for fact in facts)


def suppose(grade: str, facts: dict[str, dict], level: float | None) -> str:
    """Предположение о причине отметки. `level` – балл связи от модели, None – она новость не читала."""
    direct = [fact for key, fact in facts.items() if feed._kind(key) in feed.LEVELS]
    if not facts:
        return "Слов профиля в новости нет: она найдена по смыслу, или профиль с тех пор изменился."
    event = level is not None and level >= feed.EVENT
    if grade != "useless":
        found = f"Новость связана с фактами: {_told(direct or list(facts.values()))}."
        return found + (" Модель тоже считает ее событием для компании." if event else
                        " Модель видит в ней только фон или связи не видит, отметка ее поднимает." if level is not None
                        else "")
    if not direct:
        return f"Связь только через общее: {_told(list(facts.values()))}. Продукция, рынки и партнеры не затронуты."
    if level is not None and level < ALIEN:
        return f"Слова стоят в другом смысле: {_told(direct)}. Модель тоже не видит связи с компанией."
    if not any(fact["title"] for fact in direct):
        return f"Слова есть только в тексте статьи, заголовок о другом: {_told(direct)}."
    if not event:
        return f"Для компании это фон: {_told(direct)}. Прямых последствий модель не видит."
    return f"Сервис счел новость важной: {_told(direct)}. Почему она не нужна, по тексту не видно, укажите причину."


def _advice(key: str, grades: dict[str, int], words: list[str]) -> str:
    total = sum(grades.values())
    if total < ENOUGH:
        return ""
    if grades["useless"] == total:
        if feed._kind(key) in feed.LEVELS and words:
            return f"приводит только неважные новости. Замените {_quoted(words[:3])} в профиле более точной фразой"
        return "приводит только неважные новости. Если тема компании не важна, уберите ее из профиля"
    return "приводит полезные новости" if grades["useful"] == total else ""


def analyse(company, conn, saved) -> dict:
    """`marks` – отметки компании от последней с причиной, `facts` – что привел каждый факт, сначала самые неудачные."""
    rows = {row["news_id"]: row for row in reversed(feedback.marks(saved, company.id))}
    items = {item["id"]: item for item in check.load(conn, list(rows))}
    levels = check.scores(conn, company, list(items))
    marks, facts = [], defaultdict(lambda: {"name": "", "words": {}, "grades": dict.fromkeys(feedback.GRADES, 0)})
    for news_id, row in rows.items():
        if news_id not in items:                          # новости уже нет в базе
            continue
        found = _facts(company, items[news_id])
        marks.append({"id": news_id, "title": items[news_id]["title"], "grade": row["grade"], "reason": row["reason"],
                      "why": suppose(row["grade"], found, levels.get(news_id))})
        for key in feedback.blamed(json.loads(row["facts"]), row["reason"]):
            if key in found:
                fact = facts[key]
                fact["name"] = found[key]["name"]
                fact["words"] |= dict.fromkeys(found[key]["words"])
                fact["grades"][row["grade"]] += 1
    told = []
    for key, fact in facts.items():
        words = list(fact["words"])
        told.append({"key": key, **fact, "words": words, "advice": _advice(key, fact["grades"], words)})
    told.sort(key=lambda fact: (fact["grades"]["useful"] - fact["grades"]["useless"], -sum(fact["grades"].values())))
    return {"marks": marks, "facts": told}
