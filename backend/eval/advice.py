"""Советы, что компании сделать из-за новости: второй вопрос модели и оценка ответов человеком. В сервис не вошли.

    uv run python -m backend.eval.advice            # итог по `data/labels/advice.csv`, `results/advice.md`
    uv run python -m backend.eval.advice ask        # советы по важным новостям dev, `results/steps.md`, нужна модель

Если разбор влияния (`backend/match/impact.py`) прошел проверку, модель в том же разговоре спрашивается, что компания
может сделать (`actions_v1.md`). Совет принимается, если он относится к подтвержденному выводу, начинается с действия из
списка и говорит о том, что есть в новости или профиле. Условие записано до оценок: советы остаются на странице, если
дельных не меньше половины, а неверных не больше четверти.
"""

import csv
import re
import sys
from collections import defaultdict
from contextlib import closing

import numpy as np

from backend.company.load import load_profiles
from backend.company.schema import CompanyProfile
from backend.eval import judge, report
from backend.eval.impact import SET, choose
from backend.eval.metrics import RELEVANT_FROM
from backend.llm.client import make_client, parse_json
from backend.match import impact
from backend.match.bm25 import is_content
from backend.match.quotes import numbers, tidy
from backend.match.text import lemmas
from backend.news.store import connect

PROMPT = impact.PROMPT_PATH.with_name("actions_v1.md").read_text(encoding="utf-8")
MOST = 2                                              # советов о новости
# со свободным ответом модель советовала «увеличить продажи» или «изучить ситуацию», поэтому действия заданы списком
DOES = ("предложить", "договориться", "закупить", "запросить", "подать", "подготовить", "направить", "перенести",
        "перенаправить", "зафиксировать", "включить")
LABELS, GOOD, WRONG = report.LABELS / "advice.csv", 0.5, 0.25
GRADES = {"good": "дельный", "general": "слишком общий или очевидный", "wrong": "неверный"}


def steps(answer: str, company: CompanyProfile, text: str, found: dict) -> list[dict]:
    """Советы после проверки: `side` – к чему относится, `what` – сам совет. Кроме глагола в нем должны быть хотя бы два
    слова из новости или профиля."""
    listed, kept, facts = parse_json(answer).get("do"), {}, " ".join(impact.facts_of(company).values())
    said = {word for word in lemmas(f"{text} {company.description} {facts}") if is_content(word)}
    for raw in listed if isinstance(listed, list) else []:
        side, what = (tidy(raw.get(name)) for name in ("for", "what")) if isinstance(raw, dict) else ("", "")
        if side in impact.SIDES and found[side] and what.lower().startswith(DOES) \
                and len(said & set(lemmas(what))) > 1 and numbers(what) <= impact.numbers_of(company, text):
            kept.setdefault(what.lower(), {"side": side, "what": re.sub(r"\b([Оо]) (?=[аиоуэАИОУЭ])", r"\1б ", what)})
    return list(kept.values())[:MOST]


def propose(client, company: CompanyProfile, item) -> tuple[dict, list[dict]]:
    """Разбор влияния и советы к нему."""
    found, talk, text = impact.talk(client.chat, company, item)
    if found["kind"] == "none":
        return found, []
    sides = "\n".join(f"- {side} ({title}): {found[side]['how']}"
                      for side, title in impact.SIDES.items() if found[side])
    answer = client.chat([*talk, {"role": "user", "content": PROMPT.replace("{found}", sides)}])
    return found, steps(answer, company, text, found)


def ask(client, conn) -> str:
    """Советы по важным новостям dev."""
    companies, rows, given, analysed = load_profiles(), [], 0, 0
    pairs = [(company, judge.load_news(conn, news)) for company, news, grade in choose() if grade >= RELEVANT_FROM]
    judge.need(sum(item is not None for _, item in pairs), len(pairs), SET)
    for company, item in pairs:
        found, advice = propose(client, companies[company], item)
        analysed += found["kind"] != "none"
        given += bool(advice)
        rows += [f"| {companies[company].name} | {item['title'].replace('|', '/')} | {impact.SIDES[step['side']]} | "
                 f"{step['what']} |" for step in advice]
    text = "\n".join([
        "# Что модель советует сделать", "",
        f"Важные новости {SET} по оценке судьи. Возможность или риск найдены у {analysed}, совет дан у {given}. В "
        "остальных случаях модель ничего не предложила или ответ не прошел проверку.",
        "", "| Компания | Новость | К чему относится | Действие |", "|---|---|---|---|", *rows, ""])
    (report.RESULTS / "steps.md").write_text(text, encoding="utf-8")
    return text


def share(rows: list[dict], field: str, value: str) -> tuple[int, float, float]:
    """Сколько ответов `value` и границы 95% интервала их доли: бутстреп по компаниям."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["company"]].append(row[field] == value)
    hits, sizes = (np.array([count(group) for group in groups.values()]) for count in (sum, len))
    picks = np.random.default_rng(0).integers(len(groups), size=(10_000, len(groups)))
    low, high = np.percentile(hits[picks].sum(1) / sizes[picks].sum(1), [2.5, 97.5])
    return int(hits.sum()), float(low), float(high)


def by_human() -> str:
    with LABELS.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))

    def line(title: str, field: str, value: str) -> str:
        count, low, high = share(rows, field, value)
        return f"| {title} | {count} из {len(rows)} | {count / len(rows):.0%} ({low:.0%}–{high:.0%}) |"
    good, wrong = (share(rows, "advice", value)[0] / len(rows) for value in ("good", "wrong"))
    text = "\n".join([
        "# Полезны ли советы модели, оценки человека", "",
        f"Советов {len(rows)}, компаний {len({row['company'] for row in rows})}, новости вышли до 27.12.2026. "
        f"Записано до оценок: советы остаются в сервисе, если дельных не меньше {GOOD:.0%}, а неверных не больше "
        f"{WRONG:.0%}. Условие {'выполнено' if good >= GOOD and wrong <= WRONG else 'не выполнено'}.", "",
        "| Ответ | сколько | доля (95% интервал) |", "|---|---|---|",
        line("риск или возможность названы верно", "effect", "yes"),
        *(line(f"совет {title}", "advice", value) for value, title in GRADES.items()), ""])
    (report.RESULTS / "advice.md").write_text(text, encoding="utf-8")
    return text


if __name__ == "__main__":
    if sys.argv[1:] == ["ask"]:
        with closing(connect()) as conn:
            print(ask(make_client(), conn))
    else:
        print(by_human())
