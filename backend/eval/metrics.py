"""Метрики ранжирования и доверительные интервалы.

Оценки релевантности – целые числа по шкале 0–3: 0 – не касается компании, 1 – косвенно, 2 – заметно,
3 – критично. Неразмеченная новость считается нерелевантной (оценка 0).

nDCG по Järvelin, Kekäläinen (2002): выигрыш равен оценке, скидка 1 / log2(позиция + 1). Идеальная лента
строится из всех размеченных новостей компании, а не только из тех, что попали в ленту метода.
"""

import math
from statistics import NormalDist
from collections.abc import Callable, Mapping, Sequence

import numpy as np

Judgments = Mapping[str, int]

RELEVANT_FROM = 2  # для P@k и Recall@k релевантна новость с оценкой 2 или 3


def dcg(gains: Sequence[float]) -> float:
    return sum(gain / math.log2(position + 2) for position, gain in enumerate(gains))


def ndcg_at_k(ranking: Sequence[str], judgments: Judgments, k: int = 10) -> float:
    """nDCG@k одной ленты. Если у компании нет ни одной релевантной новости, возвращает 0."""
    gains = [judgments.get(item, 0) for item in ranking[:k]]
    ideal = sorted(judgments.values(), reverse=True)[:k]
    best = dcg(ideal)
    return dcg(gains) / best if best > 0 else 0.0


def precision_at_k(ranking: Sequence[str], judgments: Judgments, k: int = 10) -> float:
    """Доля новостей с оценкой не ниже RELEVANT_FROM среди первых k. Короткая лента не дополняется."""
    hits = sum(1 for item in ranking[:k] if judgments.get(item, 0) >= RELEVANT_FROM)
    return hits / k


def recall_at_k(ranking: Sequence[str], judgments: Judgments, k: int = 50) -> float:
    """Доля релевантных новостей компании, попавших в первые k. Нужна для оценки отбора кандидатов."""
    relevant = {item for item, grade in judgments.items() if grade >= RELEVANT_FROM}
    if not relevant:
        return 0.0
    return len(relevant.intersection(ranking[:k])) / len(relevant)


def bootstrap_interval(values: Sequence[float], level: float = 0.95, samples: int = 10_000,
                       seed: int = 0, statistic: Callable[[np.ndarray], float] = np.mean) -> tuple[float, float]:
    """Перцентильный бутстреп-интервал статистики по компаниям.

    Значения – метрика по каждой компании. Компании выбираются с возвращением, поэтому интервал
    показывает, насколько результат зависит от того, какие компании попали в выборку.
    """
    data = np.asarray(values, dtype=float)
    if data.size == 0:
        raise ValueError("нет значений для бутстрепа")
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, data.size, size=(samples, data.size))
    stats = np.apply_along_axis(statistic, 1, data[picks])
    tail = (1 - level) / 2 * 100
    low, high = np.percentile(stats, [tail, 100 - tail])
    return float(low), float(high)


def paired_permutation_test(first: Sequence[float], second: Sequence[float], samples: int = 10_000,
                            seed: int = 0) -> float:
    """Двусторонний p-value для разницы средних двух методов на одних и тех же компаниях.

    Для каждой компании берется разница метрик. Если методы равноценны, знак каждой разницы случаен, поэтому
    знаки переворачиваются наугад и считается, как часто средняя разница по модулю не меньше наблюдаемой.
    """
    a = np.asarray(first, dtype=float)
    b = np.asarray(second, dtype=float)
    if a.shape != b.shape:
        raise ValueError("у методов должны быть метрики по одним и тем же компаниям")
    if a.size == 0:
        raise ValueError("нет значений для теста")
    diffs = a - b
    observed = abs(diffs.mean())
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(samples, diffs.size))
    extreme = np.count_nonzero(np.abs((signs * diffs).mean(axis=1)) >= observed - 1e-12)
    # +1 в числителе и знаменателе: наблюдаемая разметка знаков тоже одна из возможных, p-value не бывает нулевым
    return float((extreme + 1) / (samples + 1))


def paired_bootstrap_difference(first: Sequence[float], second: Sequence[float], level: float = 0.95,
                                samples: int = 10_000, seed: int = 0) -> tuple[float, float, float]:
    """Средняя разность двух методов и ее перцентильный интервал по парному бутстрепу.

    На каждом повторе выбираются одни и те же компании для обоих методов, поэтому интервал описывает разность, а не
    два отдельных среднего. Учитывается только то, какие компании попали в выборку. Шум разметки и выбор параметров
    методов интервал не учитывает.
    """
    a = np.asarray(first, dtype=float)
    b = np.asarray(second, dtype=float)
    if a.shape != b.shape or a.size == 0:
        raise ValueError("нужны метрики обоих методов по одним и тем же компаниям")
    diffs = a - b
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, diffs.size, size=(samples, diffs.size))
    means = diffs[picks].mean(axis=1)
    tail = (1 - level) / 2 * 100
    low, high = np.percentile(means, [tail, 100 - tail])
    return float(diffs.mean()), float(low), float(high)


def holm(p_values: Mapping[str, float]) -> dict[str, float]:
    """Поправка Холма на множественные сравнения: p-value упорядочиваются по возрастанию, i-е умножается на
    (m - i), затем делается монотонным. Контролирует вероятность хотя бы одной ложной находки среди m сравнений."""
    order = sorted(p_values, key=p_values.get)
    m = len(order)
    adjusted, running = {}, 0.0
    for i, name in enumerate(order):
        running = max(running, min(1.0, (m - i) * p_values[name]))
        adjusted[name] = running
    return adjusted


def detectable_difference(first: Sequence[float], second: Sequence[float], alpha: float = 0.05,
                          power: float = 0.8) -> float:
    """Наименьшая разность средних, которую парное сравнение на тех же компаниях заметит с заданной мощностью:
    (z(1 - alpha/2) + z(power)) * s / sqrt(n), где s – стандартное отклонение разностей по компаниям. Нормальное
    приближение, как при расчете размера выборки A/B-теста. Считается на dev, чтобы знать, какие различия на test
    вообще можно отличить от шума при таком числе компаний."""
    diffs = np.asarray(first, dtype=float) - np.asarray(second, dtype=float)
    if diffs.size < 2:
        return float("nan")
    z = NormalDist().inv_cdf
    return float((z(1 - alpha / 2) + z(power)) * diffs.std(ddof=1) / math.sqrt(diffs.size))
