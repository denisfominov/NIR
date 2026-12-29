"""Порог балла связи, новый вопрос и чтение всей новости по 200 оценкам человека. Пишет `results/fit.md`.

    uv run python -m backend.eval.fit

В `data/labels/fit.csv` лежат оценки новостей за 24–25 декабря, слой выборки, вероятность попасть в нее и баллы модели:
по прежнему вопросу (`old`), по новому (`new`) и по прежнему, но со всей новостью (`whole`). Поэтому модель и база
новостей не нужны. Порог и вопрос выбирались по 12 компаниям и проверялись на других 12, правила записаны в журнале
разметки 26.12.2026 до расчета.
"""

import csv

import numpy as np
from scipy.stats import spearmanr

from backend.eval import metrics, report
from backend.match.context import ALIEN

SAVED = report.LABELS / "fit.csv"
LIMITS = (ALIEN, 0.1, 0.25, 0.5, 0.75, 1.0)
SHOWN = ("верх", "граница")                               # новости, которые были в ленте при пороге `ALIEN`
PARTS = {False: "для настройки", True: "для проверки"}


def read() -> list[dict]:
    with SAVED.open(encoding="utf-8", newline="") as file:
        return [{**row, "held": row["held"] == "1", "grade": int(row["grade"]), "weight": 1 / float(row["chance"]),
                 "score": float(row["score"] or 0), **{name: float(row[name]) for name in ("old", "new", "whole")}}
                for row in csv.DictReader(file)]


def share(rows: list[dict], chosen) -> float:
    """Доля новостей с признаком `chosen`, каждая с весом, обратным вероятности попасть в выборку."""
    total = sum(row["weight"] for row in rows)
    return sum(row["weight"] for row in rows if chosen(row)) / total if total else 0.0


def alien(rows: list[dict], limit: float) -> list[float]:
    """Доля новостей с оценкой 0 среди показанных, по компаниям."""
    return [share([row for row in rows if row["company"] == cid and row["layer"] in SHOWN and row["score"] >= limit],
                  lambda row: row["grade"] == 0) for cid in sorted({row["company"] for row in rows})]


def lost(rows: list[dict], limit: float) -> float:
    important = [row for row in rows if row["layer"] in SHOWN and row["grade"] >= metrics.RELEVANT_FROM]
    return share(important, lambda row: row["score"] < limit)


def closeness(rows: list[dict], other: str, draws: int = 5000) -> tuple[float, float, float, float]:
    """Корреляция с оценкой человека у нынешнего балла и у балла `other`, интервал разности, бутстреп по компаниям."""
    by_company = [[row for row in rows if row["company"] == cid] for cid in sorted({row["company"] for row in rows})]

    def rho(groups, name: str) -> float:
        found = [row for group in groups for row in group]
        return spearmanr([row[name] for row in found], [row["grade"] for row in found])[0]
    rng, spread = np.random.default_rng(0), []
    for _ in range(draws):
        groups = [by_company[i] for i in rng.integers(len(by_company), size=len(by_company))]
        spread.append(rho(groups, other) - rho(groups, "old"))
    return rho(by_company, "old"), rho(by_company, other), *np.percentile(spread, [2.5, 97.5])


def write() -> str:
    parts = {held: [row for row in read() if row["held"] == held] for held in PARTS}
    lines = ["# Настройка ленты по 200 оценкам человека", "",
             "| Компании | порог балла связи | потеряно важных | с оценкой 0 среди показанных | p |", "|---" * 5 + "|"]
    for held, rows in parts.items():
        before = alien(rows, ALIEN)
        for limit in LIMITS:
            now = alien(rows, limit)
            p = "–" if limit == ALIEN else f"{metrics.paired_permutation_test(now, before):.3f}"
            lines.append(f"| {PARTS[held]} | {limit} | {lost(rows, limit):.0%} | {sum(now) / len(now):.0%} | {p} |")
    lines += ["", "| Что меняется | компании | корреляция Спирмена с оценкой сейчас | после изменения | "
              "разность (95% интервал) |", "|---" * 5 + "|"]
    for change, other, title, rows in [*(("новый вопрос", "new", PARTS[held], rows) for held, rows in parts.items()),
                                       ("вся новость вместо 300 знаков", "whole", "все 24", read())]:
        now, then, low, high = closeness(rows, other)
        lines.append(f"| {change} | {title} | {now:.3f} | {then:.3f} | {then - now:+.3f} ({low:+.3f}…{high:+.3f}) |")
    text = "\n".join([*lines, ""])
    (report.RESULTS / "fit.md").write_text(text, encoding="utf-8")
    return text


if __name__ == "__main__":
    print(write())
