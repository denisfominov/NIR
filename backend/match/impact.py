"""Чем событие из новости обернется для компании: возможности, риски и что с ними можно сделать.

Проверка контекста (`backend/match/context.py`) одной цифрой отвечает, касается ли новость компании. Здесь модель
продумывает последствия: в каком смысле в новости стоят слова из профиля, как компания на событии выиграет и как
потеряет, при каком условии, насколько сильно и когда, что проверить аналитику. Она же называет вид события.

Рассуждение код проверить не может, но отбрасывает то, что ни на чем не основано. Вариант принимается, если факт с таким
номером есть в профиле, цитата есть в новости, а в пояснении нет чисел, которых нет ни в новости, ни в профиле. Если не
осталось ни одного варианта, новость считается не влияющей на компанию, какую бы силу ни поставила модель.

Если вывод прошел проверку, модель в том же разговоре получает второй вопрос: что компания может сделать
(`actions_v1.md`). Новость она уже прочитала, поэтому тратит время только на короткий ответ. Шаг принимается, если он
относится к подтвержденному выводу, начинается с действия из списка и говорит о том, что есть в новости или профиле.

Чем для компании обернется изменение курса рубля, решает правило по профилю (`backend/match/ruble.py`).
"""

import re
from pathlib import Path

from backend.company.schema import CompanyProfile
from backend.llm.client import parse_json
from backend.match import ruble
from backend.match.bm25 import is_content
from backend.match.links import news_parts, profile_facts
from backend.match.quotes import confirmed, numbers, tidy
from backend.match.text import inside, lemmas
from backend.news.sources import origin

PROMPT_VERSION, ACTIONS_VERSION = "impact_v2", "actions_v1"
PROMPT, ACTIONS = ((Path(__file__).resolve().parents[1] / "llm" / "prompts" / f"{name}.md").read_text(encoding="utf-8")
                   for name in (PROMPT_VERSION, ACTIONS_VERSION))
# Первые пять новостей модель разбирает заранее и сама, остальные до двадцатой – по кнопке: на одну уходит полминуты
AHEAD, FIRST = 5, 20
# первые десять разбираются, не дожидаясь проверки остальных. Если после сорока ответов десяти нет, то первые пять
SOON, FEW, ENOUGH = 10, 5, 40
SIDES = {"gain": "возможность", "loss": "риск"}
STEPS = 2                  # шагов в разборе
# действия из `actions_v1.md`: со свободным ответом модель советовала «увеличить продажи» или «изучить ситуацию»
DOES = ("предложить", "договориться", "закупить", "запросить", "подать", "подготовить", "направить", "перенести",
        "перенаправить", "зафиксировать", "включить")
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
    """{номер: факт}. `profile_facts` не знает о конкурентах и деньгах: в профилях эксперимента их нет."""
    facts = {fact.id: fact.text for fact in profile_facts(company)}
    facts |= {f"k{n}": f"конкурент: {fact.value}" for n, fact in enumerate(company.competitors or [], 1)}
    return facts | ({"f1": f"деньги: {company.finance}"} if company.finance else {})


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


def _talk(say, company: CompanyProfile, item) -> tuple[dict, list[dict], str] | None:
    """Разбор новости, разговор с моделью, из которого он взят, и прочитанный в нем текст. Длинную статью модель читает
    по частям, остается та, где влияние сильнее, при равенстве более ранняя. `say` отвечает на сообщения, None – ответа
    еще нет."""
    talks = []
    for text in news_parts(item):
        asked = messages(company, item, text)
        if (answer := say(asked)) is None:
            return None
        talks.append((checked(answer, company, text), [*asked, {"role": "assistant", "content": answer}], text))
    found, talk, text = max(talks, key=lambda one: one[0]["strength"])
    return found | {"dropped": sum(one["dropped"] for one, *_ in talks)}, talk, text


def ask(client, company: CompanyProfile, item) -> dict:
    """Разбор модели. Она читает новость до конца."""
    return _talk(client.chat, company, item)[0]


def _with_steps(say, company: CompanyProfile, item) -> dict | None:
    """Разбор вместе с шагами `do`. Курс рубля разбирает правило, остальное – модель."""
    if ready := ruble.effect(company, item):
        return ready
    if (read := _talk(say, company, item)) is None:
        return None
    found, talk, text = read
    if found["kind"] == "none":
        return found | {"do": []}
    sides = "\n".join(f"- {side} ({title}): {found[side]['how']}" for side, title in SIDES.items() if found[side])
    answer = say([*talk, {"role": "user", "content": ACTIONS.replace("{found}", sides)}])
    return None if answer is None else found | {"do": steps(answer, company, text, found)}


def assess(client, company: CompanyProfile, item) -> dict:
    return _with_steps(client.chat, company, item)


def known(client, company: CompanyProfile, item) -> dict | None:
    """Готовый разбор: по правилу или из кэша. None, если модель эту новость еще не разбирала."""
    return _with_steps(client.known, company, item)


def _numbers_of(company: CompanyProfile, text: str) -> set[str]:
    return numbers(" ".join([text, company.description, *facts_of(company).values()]))


def steps(answer: str, company: CompanyProfile, text: str, found: dict) -> list[dict]:
    """Что компания может сделать: `side` – к чему относится шаг, `what` – он сам. Кроме глагола в шаге должны быть хотя
    бы два слова из новости или профиля, иначе это общий совет."""
    listed, kept = parse_json(answer).get("do"), {}
    said = {word for word in lemmas(f"{text} {company.description} {' '.join(facts_of(company).values())}")
            if is_content(word)}
    for raw in listed if isinstance(listed, list) else []:
        side, what = (tidy(raw.get(name)) for name in ("for", "what")) if isinstance(raw, dict) else ("", "")
        if side in SIDES and found[side] and what.lower().startswith(DOES) and len(said & set(lemmas(what))) > 1 \
                and numbers(what) <= _numbers_of(company, text):
            what = re.sub(r"\b([Оо]) (?=[аиоуэАИОУЭ])", r"\1б ", what)          # модель пишет «о ограничении»
            kept.setdefault(what.lower(), {"side": side, "what": what})
    return list(kept.values())[:STEPS]


def checked(answer: str, company: CompanyProfile, text: str) -> dict:
    """Разбор после проверки по тексту, который видела модель. `kind`: opportunity, risk, both (и выигрыш, и потери) или
    none (заметного влияния нет),
    `dropped` – сколько вариантов отброшено."""
    raw = parse_json(answer)
    facts = facts_of(company)
    known_numbers = _numbers_of(company, text)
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
