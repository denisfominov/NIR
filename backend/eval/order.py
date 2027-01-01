"""Выбор порядка ленты по оценкам человека. Пишет `results/order.md`, база новостей и модель не нужны.

    uv run python -m backend.eval.order

Восемь вариантов ленты за 24–25 декабря: дневные сводки курсов и котировок свернуты или нет, конкуренты из справочника
подставляются или нет, балл падает с возрастом новости или нет. Человек оценил все новости их первых десяток, не видя
вариант (`data/labels/order.csv` и часть `fit.csv`). Правило записано до оценок: берется лучший вариант, а его выигрыш
считается так, чтобы выбор его не завышал: для каждой компании вариант выбирается по остальным 23. Порядок меняется,
только если такой выигрыш больше нуля и p < 0,05.
"""

import csv
import json

from backend.eval import fit, metrics, report

SAVED, LABELS = report.RESULTS / "order.json", report.LABELS / "order.csv"
NOW = "нынешняя лента"


def human() -> dict[str, dict[str, int]]:
    """Оценки человека за 24–25 декабря, {компания: {новость: оценка}}."""
    found = {}
    with LABELS.open(encoding="utf-8", newline="") as file:
        for row in [*csv.DictReader(file), *fit.read()]:
            found.setdefault(row["company"], {})[row["news_id"]] = int(row["grade"])
    return found


def chosen(scores: dict[str, list[float]]) -> tuple[list[str], list[float]]:
    """Вариант, выбранный для каждой компании по остальным, и его nDCG@10 у этой компании."""
    ways = []
    for place in range(len(scores[NOW])):
        ways.append(max(scores, key=lambda way: sum(scores[way]) - scores[way][place]))
    return ways, [scores[way][place] for place, way in enumerate(ways)]


def write() -> str:
    tops, grades = json.loads(SAVED.read_text(encoding="utf-8")), human()
    scores = {way: [metrics.ndcg_at_k(top[way], grades[cid], 10) for cid, top in tops.items()]
              for way in tops[min(tops)]}

    p = metrics.holm({way: metrics.paired_permutation_test(found, scores[NOW]) for way, found in scores.items()
                      if way != NOW})

    def versus(found: list[float]) -> str:
        diff, low, high = metrics.paired_bootstrap_difference(found, scores[NOW])
        return f"{diff:+.3f} ({low:+.3f}…{high:+.3f}) | {metrics.paired_permutation_test(found, scores[NOW]):.3f}"
    lines = ["# Порядок ленты по оценкам человека, новости 24–25.12.2026", "",
             "| Вариант | nDCG@10 | Важных в десятках | Не о компании | Разность с нынешней (95% интервал) | p | "
             "p, Холм |",
             "|---" * 7 + "|"]
    for way in sorted(scores, key=lambda one: -sum(scores[one])):
        shown = [grades[cid][news_id] for cid, top in tops.items() for news_id in top[way]]
        lines.append(f"| {way} | {sum(scores[way]) / len(tops):.3f} | "
                     f"{sum(grade >= metrics.RELEVANT_FROM for grade in shown)} из {len(shown)} | {shown.count(0)} | "
                     f"{'– | – | –' if way == NOW else f'{versus(scores[way])} | {p[way]:.3f}'} |")
    ways, found = chosen(scores)
    picked = ", ".join(f"«{way}» {ways.count(way)}" for way in sorted(set(ways), key=lambda one: -ways.count(one)))
    text = "\n".join([*lines, "", f"Выбор по остальным компаниям: {picked}.", "",
                      f"Выигрыш выбранного порядка (95% интервал) и p: {versus(found)}.", ""])
    SAVED.with_suffix(".md").write_text(text, encoding="utf-8")
    return text


if __name__ == "__main__":
    print(write())
