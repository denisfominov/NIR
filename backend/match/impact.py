"""Чем событие из новости обернется для компании: на чем она может заработать и где потерять.

Проверка контекста (`backend/match/context.py`) одной цифрой отвечает, касается ли новость компании. Здесь модель
продумывает последствия: в каком смысле в новости стоят слова из профиля, как компания на событии выиграет и как
потеряет, при каком условии, насколько сильно и когда, что проверить аналитику. Она же называет вид события.

Рассуждение код проверить не может, но отбрасывает то, что ни на чем не основано. Вариант принимается, если факт с таким
номером есть в профиле, цитата есть в новости, а в пояснении нет чисел, которых нет ни в новости, ни в профиле. Если не
осталось ни одного варианта, новость считается не влияющей на компанию, какую бы силу ни поставила модель.

Чем для компании обернется изменение курса рубля, решает правило по профилю (`backend/match/ruble.py`).
"""

import re
from pathlib import Path

from backend.company.schema import CompanyProfile
from backend.llm.client import parse_json
from backend.match import ruble
from backend.match.links import news_parts, profile_facts
from backend.match.quotes import confirmed, numbers, tidy
from backend.match.text import inside
from backend.news.sources import origin

PROMPT_VERSION = "impact_v2"
PROMPT = (Path(__file__).resolve().parents[1] / "llm" / "prompts" / f"{PROMPT_VERSION}.md").read_text(encoding="utf-8")
FIRST = 20                 # сколько первых новостей ленты разбирает модель
# первые десять разбираются, не дожидаясь проверки остальных. Если после сорока ответов десяти нет, то первые пять
SOON, FEW, ENOUGH = 10, 5, 40
SIDES = ("gain", "loss")
TYPES = {"производство", "спрос", "цены и курсы", "законы", "санкции и торговля", "суды и проверки", "аварии",
         "технологии", "сделки", "кадры", "прочее"}
TERMS = {"сразу", "месяцы", "годы"}
IF = re.compile(r"^\s*(?:при условии,?\s*(?:что|если)|если)\s+", re.IGNORECASE)      # слово «если» ставит страница


def ready_part(chosen: list[str], checked: int) -> list[str]:
    """Что из `chosen` разбирать сейчас, пока проверено `checked` новостей и проверка не закончена."""
    if len(chosen) >= SOON:
        return chosen[:SOON]
    return chosen[:FEW] if checked >= ENOUGH and len(chosen) >= FEW else []


def facts_of(company: CompanyProfile) -> dict[str, str]:
    """{номер: факт}. В профилях эксперимента конкурентов нет, поэтому `profile_facts` о них не знает."""
    facts = {fact.id: fact.text for fact in profile_facts(company)}
    return facts | {f"k{n}": f"конкурент: {fact.value}" for n, fact in enumerate(company.competitors or [], 1)}


def messages(company: CompanyProfile, item, text: str) -> list[dict]:
    facts = "\n".join(f"{key} – {text}" for key, text in facts_of(company).items())
    user = (f"Компания: {company.name}\n{company.description}\n\nФакты профиля:\n{facts}\n\n"
            f"Новость{origin(item)}:\n{text}")
    return [{"role": "system", "content": PROMPT}, {"role": "user", "content": user}]


def _side(raw, facts: dict[str, str], text: str, known: set[str], name: str) -> dict | None:
    """Вариант после проверки или None, если он ни на чем не основан. `known` – числа новости и профиля, `name` –
    название компании."""
    if not isinstance(raw, dict):
        return None
    fact, how = facts.get(tidy(raw.get("fact"))), tidy(raw.get("how"))
    condition = inside(IF.sub("", tidy(raw.get("if"))), name)
    quote = confirmed(text, tidy(raw.get("quote")))
    if fact is None or not how or not quote or not numbers(f"{how} {condition}") <= known:
        return None
    return {"how": how, "if": condition, "quote": quote, "fact": fact}


def strongest(found: list[dict]) -> dict:
    """Разбор длинной статьи, прочитанной по частям: тот, где влияние сильнее, при равенстве – более ранний."""
    return max(found, key=lambda one: one["strength"]) | {"dropped": sum(one["dropped"] for one in found)}


def ask(client, company: CompanyProfile, item) -> dict:
    """Разбор модели. Она читает новость до конца."""
    answers = [checked(client.chat(messages(company, item, text)), company, text) for text in news_parts(item)]
    return strongest(answers)


def assess(client, company: CompanyProfile, item) -> dict:
    """Разбор для страницы: курс рубля разбирает правило, остальное – модель."""
    return ruble.effect(company, item) or ask(client, company, item)


def known(client, company: CompanyProfile, item) -> dict | None:
    """Готовый разбор: по правилу или из кэша. None, если модель эту новость еще не разбирала."""
    if ready := ruble.effect(company, item):
        return ready
    texts = news_parts(item)
    answers = [client.known(messages(company, item, text)) for text in texts]
    if None in answers:
        return None
    return strongest([checked(answer, company, text) for answer, text in zip(answers, texts)])


def checked(answer: str, company: CompanyProfile, text: str) -> dict:
    """Разбор после проверки по тексту, который видела модель. `kind`: opportunity, risk, both (и выигрыш, и потери) или
    none (заметного влияния нет),
    `dropped` – сколько вариантов отброшено."""
    raw = parse_json(answer)
    facts = facts_of(company)
    known_numbers = numbers(" ".join([text, company.description, *facts.values()]))
    strength = raw.get("strength") if raw.get("strength") in (1, 2, 3) else 0
    sides = {side: _side(raw.get(side), facts, text, known_numbers, company.name) for side in SIDES}
    dropped = sum(bool(raw.get(side)) and sides[side] is None for side in SIDES)
    if not strength:
        sides = dict.fromkeys(SIDES)
    gain, loss = (sides[side] for side in SIDES)
    term, event, check = (tidy(raw.get(field)) for field in ("term", "type", "check"))
    found = bool(gain or loss)
    return {"kind": "both" if gain and loss else "opportunity" if gain else "risk" if loss else "none",
            "sense": tidy(raw.get("sense")), **sides, "strength": strength if found else 0,
            "term": term if found and term in TERMS else "", "check": inside(check, company.name) if found else "",
            "type": event if event in TYPES else "прочее", "dropped": dropped}
