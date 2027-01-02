"""Лента сервиса и выдача Google Новостей по названию компании, 22–23 декабря, 12 компаний. Пишет `results/google.md`.

    uv run python -m backend.eval.google

В `data/labels/google.csv` первые десятки Google, сервиса и BM25. Выдачу Google скопировал человек 29 декабря: открывать
поиск программам сайт запрещает. Судья видел только заголовок и издание, у всех систем одинаково, и не знал, чья это
новость. Условия записаны в журнале до оценок: новость не за 22–23 декабря по Москве получает 0, пустое место тоже,
сервис называется точнее, только если интервал разности не накрывает ноль и с проверкой дат, и без нее.
"""

import csv
import re
from collections import defaultdict

from backend.eval import metrics, report
from backend.service import feed

LABELS, SAVED, DAYS = report.LABELS / "google.csv", report.RESULTS / "google.md", ("2026-12-22", "2026-12-23")
OURS, GOOGLE = "лента сервиса", "Google Новости"


def read() -> dict[str, dict[str, list[dict]]]:
    """{система: {компания: новости по порядку}}. Компания без единой новости записана строкой без заголовка."""
    found = defaultdict(lambda: defaultdict(list))
    with LABELS.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            place = found[row["system"]][row["company"]]
            if row["title"]:
                place.append(row | {"grade": int(row["grade"] or 0), "silent": not row["grade"]})
    return found


def key(title: str) -> str:
    return " ".join(re.findall(r"\w+", title.lower().replace("ё", "е")))


def value(news: dict, strict: bool) -> int:
    return news["grade"] if news["date"] in DAYS or not strict else 0


def scores(systems: dict, name: str, strict: bool) -> list[float]:
    """nDCG@10 по компаниям. Лучший порядок составляется из новостей всех систем."""
    found = []
    for company, top in systems[name].items():
        pool = defaultdict(int)
        for tops in systems.values():
            for news in tops[company]:
                pool[key(news["title"])] = max(pool[key(news["title"])], value(news, strict))
        shown = [key(news["title"]) if value(news, strict) else f"-{place}" for place, news in enumerate(top)]
        found.append(metrics.ndcg_at_k(shown, pool, 10))
    return found


def events(top: list[dict], strict: bool) -> int:
    """Важные новости десятки, несколько новостей об одном событии считаются одной."""
    under = feed.similar([{"id": place, "title": news["title"], "market": False} for place, news in enumerate(top)])
    return sum(value(news, strict) >= metrics.RELEVANT_FROM for place, news in enumerate(top) if place not in under)


def table(systems: dict, strict: bool) -> list[str]:
    ours = scores(systems, OURS, strict)
    lines = ["| Система | nDCG@10 | Сервис точнее на (95% интервал) | Важных событий | Мест без новости о компании |",
             "|---" * 5 + "|"]
    for name, tops in systems.items():
        own, gap = scores(systems, name, strict), "–"
        if name != OURS:
            gap = "{:+.3f} ({:+.3f}…{:+.3f})".format(*metrics.paired_bootstrap_difference(ours, own))
        empty = 10 * len(tops) - sum(value(news, strict) > 0 for top in tops.values() for news in top)
        lines.append(f"| {name} | {sum(own) / len(own):.3f} | {gap} | "
                     f"{sum(events(top, strict) for top in tops.values())} | {empty} из {10 * len(tops)} |")
    return lines


def write() -> str:
    systems = read()
    shown = [news for top in systems[GOOGLE].values() for news in top]
    fresh = [news for news in shown if news["date"] in DAYS]
    big = [news for news in fresh if news["grade"] >= metrics.RELEVANT_FROM]
    silent = sum(news["silent"] for tops in systems.values() for top in tops.values() for news in top)
    text = "\n".join([
        "# Лента сервиса и Google Новости, 22–23.12.2026", "",
        f"Компаний {len(systems[GOOGLE])}, новостей Google {len(shown)}, за эти два дня из них {len(fresh)}. "
        f"Судья оценивал заголовок и издание, без его ответа {silent}: сервер оборвал ответ, такая новость считается "
        "неважной.",
        "", "## С проверкой дат", "", *table(systems, True), "", "## Без проверки дат", "", *table(systems, False),
        "", "## Что из выдачи Google есть в базе сервиса", "",
        f"Событие есть в базе у {sum(news['known'] == '1' for news in fresh)} новостей из {len(fresh)}, среди важных у "
        f"{sum(news['known'] == '1' for news in big)} из {len(big)}. Наличие решено по чтению заголовков.", ""])
    SAVED.write_text(text, encoding="utf-8")
    return text


if __name__ == "__main__":
    print(write())
