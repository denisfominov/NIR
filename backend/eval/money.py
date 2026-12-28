"""Порядок ленты с учетом финансового эффекта. Пишет `results/money.json` и `results/money.md`.

    uv run python -m backend.eval.money --ask             # ответы модели, около 25 минут, можно прервать и продолжить
    uv run python -m backend.eval.money --judge           # недостающие оценки судьи и ее ответы об эффекте
    uv run python -m backend.eval.money                   # таблица

Условия записаны до расчета в `data/labels/README.md`, 25.12.2026. Новости dev. Балл M3 и ответы на вопрос о связи взяты
из `results/depth.json`, оценки судьи – из разметки dev и того же файла, новые лежат в `results/money.json`.
"""

import argparse
import csv
import json
from collections import Counter

from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score

from backend.company import store
from backend.company.load import load_profiles
from backend.config import get_settings
from backend.eval import depth, judge, metrics, report
from backend.eval.service_check import ServiceRanker
from backend.eval.slice import load_set, week_label, weeks
from backend.llm.client import LLMUnavailable, make_client
from backend.match import context, money
from backend.match.context import ALIEN
from backend.match.score import Weights, freshness, matcher_for
from backend.match.tags import published
from backend.news.store import connect
from backend.service import feed

SAVED = report.RESULTS / "money.json"
NOW, EFFECT, BOTH = "1. M3 × связь", "2. M3 × эффект", "3. M3 × связь, первые 30 × эффект"
PLAIN, QUICK = "4. свежесть × эффект", "5. как 3, связь сначала у 60"
FEED, PAID = "Лента сервиса", "Лента сервиса, первые 30 × эффект"
PAGE, FASTER = "Лента сервиса, как 5", "то же, связь сначала у 40"
EARLY = {PAGE: 60, FASTER: 40}
BASES = {NOW: NOW, EFFECT: NOW, BOTH: NOW, PLAIN: NOW, QUICK: NOW, FEED: FEED, PAID: FEED, PAGE: FEED, FASTER: PAGE}
QUICK_DEPTH = 60
MISSED = 0.05


def save(data: dict) -> None:
    SAVED.write_text(json.dumps(data, ensure_ascii=False) + "\n", encoding="utf-8")


def related(cid: str, known: dict, count: int = 100) -> dict[str, float]:
    """{новость: балл M3 × балл связи} для первых `count` новостей без посторонних, от большего."""
    return depth.by_both(known, cid, count)


def service(company, items: list, now, client) -> tuple[dict[str, float], tuple]:
    """{новость: балл} ленты сервиса по порядку и то, из чего ее строит страница. Все ответы о связи уже в кэше."""
    ranker = ServiceRanker(client)
    ids = ranker(company, items, now, 100)
    return {news_id: ranker.scores[news_id] for news_id in ids}, ranker.arranged


def leading(news: list[dict], first: list[str], read, quick: int) -> list[str]:
    """О каких новостях спрашивать об эффекте: лучшие из `quick` первых проверенных. Пусто, пока первые не проверены, но
    у доли `MISSED` из них сервер мог оборвать ответ."""
    early = set(first[:quick])
    if len(early - set(read)) > MISSED * len(early):
        return []
    return [n["id"] for n in news if n["id"] in early and n["id"] in read and not (n["market"] or n["unrelated"])
            ][:money.FIRST]


def by_effect(news: list[dict], top: list[str], effect: dict[str, float]) -> list[dict]:
    """Новости `top` впереди, по произведению балла и эффекта, остальные ниже в прежнем порядке. Место новости из `top`
    известно, если ее не обойдет ни одна из тех, об эффекте которых модель еще не ответила."""
    found = {n["id"]: {**n} for n in news}
    waiting = max((found[news_id]["score"] for news_id in top if news_id not in effect), default=0)
    for news_id in top:
        entry = found[news_id]
        entry["score"] = round(entry["score"] * effect.get(news_id, context.NEUTRAL), 2)
        entry["settled"] = not waiting or news_id in effect and entry["score"] >= feed.CAP * waiting
    rest = [{**found[n["id"]], "settled": n["settled"] and not waiting} for n in news if n["id"] not in top]
    return sorted((found[news_id] for news_id in top), key=lambda entry: entry["score"], reverse=True) + rest


def arrange(arranged: tuple, effects, quick: int) -> list[dict]:
    """Лента страницы, переставленная по эффекту. `effects` – функция: по номерам новостей готовые ответы."""
    _, _, first, scores = arranged
    news = feed.arrange(*arranged)
    if top := leading(news, first, scores, quick):
        news = by_effect(news, top, effects(top))
    elif set(first) - set(scores):                        # порядок первых новостей еще изменится
        news = [{**n, "settled": False} for n in news]
    under = feed.similar(news)
    topics = feed.common_topics([n for n in news if not (n["market"] or n["unrelated"] or n["id"] in under)])
    return [{**n, "under": under.get(n["id"], ""), "topic": topics.get(n["id"], "")} for n in news]


def page(arranged: tuple, effect: dict[str, float], quick: int = EARLY[PAGE]) -> tuple[list[str], list[str]]:
    """Лента страницы с ответами `effect` без сворачивания похожих и новости, об эффекте которых она спрашивает."""
    asked = []

    def effects(ids):
        asked.extend(ids)
        return {news_id: effect[news_id] for news_id in ids if news_id in effect}
    shown = arrange(arranged, effects, quick)
    return [entry["id"] for entry in shown if not (entry["market"] or entry["unrelated"])], asked


def waiting(arranged: tuple, effect: dict[str, float], quick: int = EARLY[PAGE], size: int = 10) -> tuple[int, int]:
    """После скольких ответов модели на странице стоят первые `size` новостей: в прежнем порядке и с эффектом."""
    found, near, first, scores = arranged
    before, _ = depth.settled(found, near, first, scores, feed.CAP, size)
    _, asked = page(arranged, {}, quick)
    for count in range(len(asked) + 1):
        ready = {news_id: effect[news_id] for news_id in asked[:count]}
        read = {news_id: scores[news_id] for news_id in first[:quick] if news_id in scores}
        shown = arrange((found, near, first, read), lambda ids, ready=ready: ready, quick)
        if len(feed.visible([entry for entry in shown if entry["settled"]], size)) == size:
            return before, len(read) + count
    return before, len(first) + len(asked)


def questions(known: dict, feeds: dict, pages: dict, cid: str) -> tuple[list[str], list[str], list[str]]:
    """О каких новостях спрашивать: для порядков 3 и 5, остальные связанные, для ленты сервиса."""
    first = dict.fromkeys(news_id for count in (100, QUICK_DEPTH)
                          for news_id in list(related(cid, known, count))[:money.FIRST])
    return list(first), [i for i in related(cid, known) if i not in first], list(dict.fromkeys(
        [*list(feeds[cid])[:money.FIRST], *page(pages[cid], {})[1],
         *page(pages[cid], {}, EARLY[FASTER])[1]]))


def ask(data: dict, known: dict, feeds: dict, pages: dict, companies: dict, by_id: dict) -> None:
    """Ответы об эффекте. Сначала те, что нужны порядкам 3 и 5, потом лента сервиса, потом остальные."""
    client, rivals = make_client(), {cid: store.with_competitors(company) for cid, company in companies.items()}
    parts = {cid: questions(known, feeds, pages, cid) for cid in companies}
    for name, part, profiles in (("effect", 0, companies), ("paid", 2, rivals), ("effect", 1, companies)):
        for cid, ids in parts.items():
            found = data[name].setdefault(cid, {})
            for news_id in ids[part]:
                if news_id not in found:
                    found[news_id] = round(money.ask(client, profiles[cid], by_id[news_id]), 4)
            save(data)


def timely(company, item, now) -> float:
    """Свежесть и сомнения M3 без весов фактов."""
    matcher = matcher_for(company)
    named = any(evidence.kind == "name" for evidence in matcher.evidence(item))
    doubts = matcher.doubts(item, named)
    return freshness(published(item), now, Weights().half_life_hours) * Weights().doubt ** len(doubts)


def orders(data: dict, known: dict, feeds: dict, pages: dict, companies: dict, by_id: dict,
           now) -> dict[str, dict[str, list[str]]]:
    """{порядок: {компания: первые десять новостей}}."""
    found = {}
    for cid, company in companies.items():
        both, effect, base = related(cid, known), data["effect"][cid], known["base"][cid]
        quick = related(cid, known, QUICK_DEPTH)
        by_effect = {i: base[i] * effect[i] for i in both}
        plain = {i: timely(company, by_id[i], now) * effect[i] for i in both}
        first = money.reorder(list(quick), quick, effect)[:money.FIRST]
        lists = {NOW: list(both), EFFECT: sorted(both, key=by_effect.get, reverse=True),
                 BOTH: money.reorder(list(both), both, effect), PLAIN: sorted(both, key=plain.get, reverse=True),
                 QUICK: first + [i for i in both if i not in first], FEED: list(feeds[cid]),
                 PAID: money.reorder(list(feeds[cid]), feeds[cid], data["paid"][cid]),
                 **{name: page(pages[cid], data["paid"][cid], quick)[0] for name, quick in EARLY.items()}}
        for name, ids in lists.items():
            found.setdefault(name, {})[cid] = ids[:10]
    return found


def assess(data: dict, companies: dict, grades: dict, tops: dict) -> None:
    """Судья оценивает новости первых десяток, у которых оценки еще нет."""
    client, conn = make_client(model=get_settings().judge_model), connect()
    for cid, news_id in sorted({(cid, i) for feeds in tops.values() for cid, ids in feeds.items() for i in ids}):
        if grades[cid].get(news_id) is None and news_id not in data["grades"].setdefault(cid, {}):
            news = judge.load_news(conn, news_id)
            try:
                data["grades"][cid][news_id], _ = judge.grade(
                    client, companies[cid], news, week_label(report.SLICES / "dev.json", news["published_at"]))
            except LLMUnavailable:
                continue
            save(data)


def second(data: dict, companies: dict, tops: dict) -> None:
    """Модель-судья отвечает на тот же вопрос об эффекте: прежняя и новая лента сервиса сравниваются по ее ответам."""
    client, conn, answers = make_client(model=get_settings().judge_model), connect(), data.setdefault("second", {})
    for cid, company in companies.items():
        found = answers.setdefault(cid, {})
        for news_id in dict.fromkeys(tops[FEED][cid] + tops[PAGE][cid] + tops[FASTER][cid]):
            if news_id not in found:
                found[news_id] = round(money.ask(client, company, judge.load_news(conn, news_id)), 4)
        save(data)


def by_second(answers: dict, tops: dict) -> str:
    """Средняя ступень эффекта в первых десятках по ответам судьи."""
    before, after = ([sum(answers[cid][i] for i in ids) / len(ids) for cid, ids in tops[name].items()]
                     for name in (FEED, FASTER))
    mean, low, high = metrics.paired_bootstrap_difference(after, before)
    return (f"Ступень эффекта в первых десятках ленты сервиса по ответам судьи: {sum(before) / len(before):.2f} в "
            f"прежнем порядке и {sum(after) / len(after):.2f} в новом (связь сначала у 40), "
            f"разность {mean:+.2f} ({low:+.2f}…{high:+.2f}).")


def significance(tops: dict, scores: dict, grades: dict, order: list[str]) -> list[str]:
    """Значимость трех порядков сервиса против прежнего: по nDCG@10 и по числу важных новостей в десятках."""
    important = {name: [sum((grades[cid].get(i) or 0) >= metrics.RELEVANT_FROM for i in feeds[cid]) for cid in order]
                 for name, feeds in tops.items()}
    lines = ["| Порядок сервиса против прежнего | разность nDCG@10 (95% интервал) | p | с поправкой Холма | "
             "p по важным | с поправкой Холма |", "|---" * 6 + "|"]
    quality, found = ({name: metrics.paired_permutation_test(values[name], values[FEED])
                       for name in (PAID, PAGE, FASTER)} for values in (scores, important))
    gain = {name: "{:+.3f} ({:+.3f}…{:+.3f})".format(
        *metrics.paired_bootstrap_difference(scores[name], scores[FEED])) for name in quality}
    return lines + [f"| {name} | {gain[name]} | {quality[name]:.3f} | {metrics.holm(quality)[name]:.3f} | "
                    f"{found[name]:.3f} | "
                    f"{metrics.holm(found)[name]:.3f} |" for name in quality]


def by_choice() -> str:
    """Какой из двух порядков человек выбрал, не зная, где какой. Двусторонний знаковый критерий без «одинаково»."""
    with (report.LABELS / "orders-dev.csv").open(encoding="utf-8") as file:
        chosen = Counter(row["choice"] for row in csv.DictReader(file))
    before, after = chosen["прежний"], chosen["с эффектом"]
    return (f"Слепое сравнение человеком: прежний порядок лучше у {before} компаний, с эффектом у {after}, одинаково у "
            f"{chosen['одинаково']}, p = {binomtest(after, before + after).pvalue:.3f}.")


def by_human(companies: dict) -> dict[str, float]:
    """Площадь под ROC-кривой на парах, оцененных человеком: важные (2–3) против остальных."""
    client, conn, links, both, marks = make_client(), connect(), [], [], []
    for path in sorted((report.LABELS / "dev-check").glob("*.csv")):
        for row in csv.DictReader(path.open(encoding="utf-8")):
            if row["grade"]:
                item, company = judge.load_news(conn, row["news_id"]), companies[path.stem]
                link = context.ask(client, company, item)
                links.append(link)
                both.append(link * money.ask(client, company, item))
                marks.append(int(row["grade"]) >= metrics.RELEVANT_FROM)
    return {"связь": roc_auc_score(marks, links), "связь × эффект": roc_auc_score(marks, both)}


def write(tops: dict, grades: dict, human: dict, waits: dict[str, list[tuple[int, int]]], answers: dict) -> str:
    order = sorted(cid for cid, known in grades.items() if any(known.values()))
    scores = {name: [metrics.ndcg_at_k(feeds[cid], grades[cid], 10) for cid in order] for name, feeds in tops.items()}
    lines = ["# Порядок ленты с учетом финансового эффекта", "",
             f"Новости dev, компаний {len(order)}. Эффект – ступень 0–3 по вопросу `{money.PROMPT_VERSION}`, "
             f"посторонние новости во всех порядках убраны по баллу связи ниже {ALIEN}.", "",
             "| Порядок | nDCG@10 | разность с нынешним (95% интервал) | важных в десятках | с оценкой 3 | "
             "не о компании |", "|---" * 6 + "|"]
    for name, values in scores.items():
        shown = [grades[cid].get(i) for cid, ids in tops[name].items() for i in ids]
        mean, low, high = metrics.paired_bootstrap_difference(values, scores[BASES[name]])
        diff = "–" if BASES[name] == name else f"{mean:+.3f} ({low:+.3f}…{high:+.3f})"
        lines.append(f"| {name} | {sum(values) / len(values):.3f} | {diff} | "
                     f"{sum((grade or 0) >= metrics.RELEVANT_FROM for grade in shown)} | {shown.count(3)} | "
                     f"{shown.count(0)} из {len(shown)} |")
    lines += ["", *significance(tops, scores, grades, order), "",
              "Площадь под ROC-кривой на парах, оцененных человеком, важные против остальных: "
              + ", ".join(f"{name} – {value:.3f}" for name, value in human.items()) + ".", "",
              "Важных новостей в первых тройках: " + ", ".join(
                  "{} – {}".format(name, sum((grades[cid].get(i) or 0) >= metrics.RELEVANT_FROM
                                             for cid in order for i in tops[name][cid][:3]))
                  for name in (FEED, FASTER)) + ".", "",
              "Сколько ответов модели ждать, если связь сначала проверяется у 40 новостей:", "",
              "| Видно на странице | прежний порядок, медиана | три четверти компаний | с эффектом, медиана | "
              "три четверти |",
              "|---" * 5 + "|",
              *("| {} | {} | {} | {} | {} |".format(name, *(sorted(part)[len(part) * share // 4]
                                                            for part in zip(*counts) for share in (2, 3)))
                for name, counts in waits.items()),
              "", by_second(answers, tops), "", by_choice(), ""]
    text = "\n".join(lines)
    (report.RESULTS / "money.md").write_text(text, encoding="utf-8")
    return text


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ask", action="store_true")
    parser.add_argument("--judge", action="store_true")
    args = parser.parse_args()
    items, start, end = load_set(report.SLICES / "dev.json")
    (_, now), = weeks(start, end)
    companies, by_id, client = load_profiles(), {item["id"]: item for item in items}, make_client()
    known = json.loads(depth.SAVED.read_text(encoding="utf-8"))
    data = {"effect": {}, "paid": {}, "grades": {}}
    if SAVED.exists():
        data |= json.loads(SAVED.read_text(encoding="utf-8"))
    feeds, pages = {}, {}
    for cid, company in companies.items():
        feeds[cid], pages[cid] = service(company, items, now, client)
    if args.ask:
        ask(data, known, feeds, pages, companies, by_id)
        return
    judged = {cid: marks for (cid, _), marks in report.read_labeled("dev")[1].items()}
    tops = orders(data, known, feeds, pages, companies, by_id, now)
    grades = {cid: judged[cid] | known["grades"].get(cid, {}) for cid in judged}
    if args.judge:
        assess(data, companies, grades, tops)
        second(data, companies, tops)
    grades = {cid: {i: grade for marks in (data["grades"].get(cid, {}), first) for i, grade in marks.items()
                    if grade is not None} for cid, first in grades.items()}
    print(write(tops, grades, by_human(companies),
                {name: [waiting(pages[cid], data["paid"][cid], EARLY[FASTER], size) for cid in companies]
                 for name, size in (("первая новость", 1), ("десятая", 10))}, data["second"]))


if __name__ == "__main__":
    main()
