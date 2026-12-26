"""Можно ли здесь применить обучение с подкреплением: симуляция контекстного бандита. Пишет `results/bandit.md`.

    uv run python -m backend.eval.bandit                # около минуты, база новостей и языковая модель не нужны

Обучение с учителем получает готовый ответ для каждого примера. В обучении с подкреплением агент сам выбирает действие
и видит награду только за него, поэтому должен иногда пробовать то, в чем не уверен. Здесь состояние – компания и
признаки новостей M5, действие – десять новостей для показа, награда новости – 1, если она важна, иначе 0. Показ не
влияет на то, какие новости выйдут завтра, поэтому цепочка состояний не нужна и задача сводится к контекстному бандиту.

Компании приходят в случайном порядке, у каждой одна лента. Награда предсказывается байесовской линейной регрессией,
новости выбираются выборкой Томпсона: веса берутся случайно из их апостериорного распределения, разброс умножен на
«силу исследования». При силе 0 берется среднее – это то же обучение по отметкам, но без проб.
"""

import csv

import numpy as np

from backend.eval import metrics, report
from backend.match.learned import FEATURES
from backend.match.score import Weights

SHOWN = 10                               # новостей в ленте, на каждую пользователь ставит отметку
ORDERS = 200                             # случайных порядков компаний
STRENGTHS = (0.0, 0.5, 1.0, 2.0, 4.0)    # 1 – обычная выборка Томпсона


def read_pairs(path=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Признаки, награды и компании обучающей выборки M5."""
    with (path or report.RESULTS / "m5-dev.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    return (np.array([[float(row[name]) for name in FEATURES] for row in rows]),
            np.array([float(row["важна"]) for row in rows]), np.array([row["компания"] for row in rows]))


def prepared(X: np.ndarray) -> np.ndarray:
    """Стандартизованные признаки и столбец единиц для свободного члена."""
    spread = X.std(axis=0)
    return np.c_[(X - X.mean(axis=0)) / np.where(spread > 0, spread, 1), np.ones(len(X))]


def simulate(Z: np.ndarray, reward: np.ndarray, feeds: list[np.ndarray], strength: float,
             rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Один проход по лентам: важных новостей в показанной десятке по компаниям и по очереди показа."""
    precision, target = np.eye(Z.shape[1]), np.zeros(Z.shape[1])
    by_company, by_turn = np.zeros(len(feeds)), []
    for number in rng.permutation(len(feeds)):
        rows, covariance = feeds[number], np.linalg.inv(precision)
        weights = covariance @ target
        if strength:
            weights = rng.multivariate_normal(weights, strength ** 2 * reward.var() * covariance)
        shown = rows[np.argsort(-(Z[rows] @ weights) + rng.normal(0, 1e-9, len(rows)))[:SHOWN]]
        precision += Z[shown].T @ Z[shown]          # агент видит награду только за показанные новости
        target += Z[shown].T @ reward[shown]
        by_company[number] = reward[shown].sum()
        by_turn.append(reward[shown].sum())
    return by_company, np.array(by_turn)


def m3_found(X: np.ndarray, reward: np.ndarray, feeds: list[np.ndarray]) -> float:
    """Сколько важных новостей ставят в десятку заданные вручную веса M3 на тех же признаках, без обучения."""
    column = {name: X[:, number] for number, name in enumerate(FEATURES)}
    base = Weights()
    score = sum(getattr(base, kind) * column[kind] * (1 + (base.title_bonus - 1) * column[f"{kind} в заголовке"])
                for kind in ("name", "term", "topic", "industry", "geo"))
    age = np.expm1(column["возраст, ч (log)"])
    score = score * 0.5 ** (column[FEATURES[10]] + column[FEATURES[11]]) * 2 ** (-age / base.half_life_hours)
    return sum(reward[rows[np.argsort(-score[rows], kind="stable")[:SHOWN]]].sum() for rows in feeds)


def main() -> None:
    X, reward, companies = read_pairs()
    Z, feeds = prepared(X), [np.flatnonzero(companies == name) for name in sorted(set(companies))]
    third, plain = len(feeds) // 3, None
    lines = [f"# Контекстный бандит на разметке dev\n\nЛент {len(feeds)}, новостей {len(X)}, важных "
             f"{int(reward.sum())}. Средние по {ORDERS} случайным порядкам компаний, начальных знаний нет.\n",
             "| Сила исследования | найдено важных | в первых 8 лентах | в последних 8 | разность с силой 0 на ленту, "
             "95% интервал |", "|---|---|---|---|---|"]
    for strength in STRENGTHS:
        runs = [simulate(Z, reward, feeds, strength, np.random.default_rng(seed)) for seed in range(ORDERS)]
        found, turns = np.mean([run[0] for run in runs], axis=0), np.mean([run[1] for run in runs], axis=0)
        plain = found if plain is None else plain
        low, high = metrics.bootstrap_interval(list(found - plain))
        gap = f"{(found - plain).mean():+.2f} ({low:+.2f}…{high:+.2f})" if strength else "–"
        lines.append(f"| {strength:g} | {found.sum():.1f} | {turns[:third].sum():.1f} | {turns[-third:].sum():.1f} | "
                     f"{gap} |")
    lines.append(f"\nВеса M3 без обучения на тех же признаках находят {m3_found(X, reward, feeds):.0f}.")
    path = report.RESULTS / "bandit.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
