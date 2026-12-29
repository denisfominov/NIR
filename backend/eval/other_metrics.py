"""Меняется ли вывод, если порядок новостей мерить не nDCG@10, а другой известной метрикой.

    uv run python -m backend.eval.other_metrics

Берутся сохраненные ленты и оценки, база новостей и модели не нужны. Сравнение сделано 27.12, после всех расчетов:
главная метрика выбрана 14.12, до первых результатов, и от этой таблицы не зависит. MRR, MAP и полнота делят новости на
важные (оценка 2–3) и остальные, поэтому считаются только у компаний, где важная новость есть. Таблица пишется в
`results/metrics.md`.
"""

import json

from backend.eval import metrics, report, service_check
from backend.eval.metrics import RELEVANT_FROM, Judgments, ndcg_at_k


def _hits(ranking: list[str], grades: Judgments) -> list[int]:
    """Места важных новостей в первой десятке, с единицы."""
    return [place for place, news_id in enumerate(ranking[:10], 1) if grades.get(news_id, 0) >= RELEVANT_FROM]


def reciprocal_rank(ranking: list[str], grades: Judgments) -> float | None:
    """Единица, деленная на место первой важной новости."""
    return next((1 / place for place in _hits(ranking, grades)), 0.0) if report.important(grades) else None


def average_precision(ranking: list[str], grades: Judgments) -> float | None:
    """Доля важных среди новостей не ниже каждой найденной важной, в среднем по важным. Ненайденная дает ноль."""
    total = min(report.important(grades), 10)
    return sum(i / place for i, place in enumerate(_hits(ranking, grades), 1)) / total if total else None


def recall(ranking: list[str], grades: Judgments) -> float | None:
    total = report.important(grades)
    return len(_hits(ranking, grades)) / total if total else None


METRICS = {
    "nDCG@10": ndcg_at_k,
    "nDCG@5": lambda ranking, grades: ndcg_at_k(ranking, grades, 5),
    "nDCG@3": lambda ranking, grades: ndcg_at_k(ranking, grades, 3),
    "MRR, место первой важной": reciprocal_rank,
    "MAP@10": average_precision,
    "полнота, доля найденных важных": recall,
    "доля новостей о компании": lambda ranking, grades: sum(grades.get(one, 0) > 0 for one in ranking[:10]) / 10,
}


def compare(ours: dict[str, list[str]], theirs: dict[str, list[str]], grades: dict[str, Judgments]) -> list[tuple]:
    """Для каждой метрики: среднее у двух способов, разность с 95% интервалом, p и число компаний."""
    rows = []
    for name, metric in METRICS.items():
        pairs = [(metric(ours[key], grades[key]), metric(theirs[key], grades[key])) for key in ours]
        first, second = zip(*[pair for pair in pairs if None not in pair])
        rows.append((name, sum(first) / len(first), sum(second) / len(second),
                     *metrics.paired_bootstrap_difference(first, second),
                     metrics.paired_permutation_test(first, second), len(first)))
    return rows


def results() -> dict[str, list[tuple]]:
    """M4 против BM25 на test и лента сервиса против BM25 на 22–23.12."""
    runs, (_, judged, _) = report.read_runs("test")["methods"], report.read_labeled("test")
    fresh = json.loads(service_check.SAVED.read_text(encoding="utf-8"))
    words = service_check.WORDS

    def tops(feeds: dict, method: str) -> dict:
        return {key: found[method] for key, found in feeds.items()}

    return {"M4 и BM25, 18–21.12": compare(tops(runs, report.LLM_METHOD), tops(runs, words), judged),
            "Лента сервиса и BM25, 22–23.12": compare(tops(fresh["tops"], service_check.SERVICE),
                                                      tops(fresh["tops"], words), fresh["grades"])}


def main() -> None:
    lines = ["# Другие метрики порядка", "",
             "p – парный перестановочный тест без поправки на число метрик, интервал – 95%, бутстреп по компаниям."]
    for title, rows in results().items():
        lines += ["", f"## {title}", "", "| Метрика | " + " | ".join(title.split(",")[0].split(" и ")) +
                  " | разность (95% интервал) | p | компаний |", "|---" * 6 + "|"]
        lines += [f"| {name} | {ours:.3f} | {theirs:.3f} | {diff:+.3f} ({low:+.3f}…{high:+.3f}) | "
                  f"{'< 0.001' if p < 0.001 else f'{p:.3f}'} | {count} |"
                  for name, ours, theirs, diff, low, high, p, count in rows]
    text = "\n".join([*lines, ""])
    (report.RESULTS / "metrics.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
