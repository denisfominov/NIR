"""Чувствительность к параметрам: сохраняется ли вывод при других весах, полураспаде и глубине M4, без проверки цитат,
и не занижен ли бейзлайн BM25.

    uv run python -m backend.eval.sensitivity

Считается на dev и пишется в `results/dev-sensitivity.md`. Параметры по этой таблице не выбираются. Оценены первые
десятки методов и вариантов абляции, а здесь наборов весов сотни, и новость без оценки считается неважной. Поэтому
набор, который поднял новую новость, проигрывает, даже если она важная. Чтобы отделить этот эффект, рядом стоит nDCG@10
только по оцененным новостям: из ленты убираются новости без оценки (Sakai, 2007).
"""

import random
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from statistics import median, quantiles

from backend.eval import metrics, report, run
from backend.eval.slice import load_set
from backend.llm.client import OffClient, make_client
from backend.match.bm25 import by_bm25, index_of, profile_query
from backend.match.links import LinkRanker, link_score
from backend.match.score import KINDS, Weights, freshness, rank
from backend.match.tags import news_text

NAMES = {"name": "вес имени", "term": "вес фразы профиля", "topic": "вес темы", "industry": "вес отрасли",
         "geo": "вес географии", "title_bonus": "множитель заголовка", "doubt": "множитель сомнения",
         "half_life_hours": "полураспад, ч"}
DEPTHS = (5, 10, 20, 30)
RANDOM_SETS = 200
K1, B = (0.5, 1.0, 1.5, 2.0, 2.5), (0.0, 0.25, 0.5, 0.75, 1.0)
BM25, QUERY = "M1 BM25", "запрос мониторинга"
ALL = 100_000                                             # лента целиком


def variants() -> dict[str, Weights]:
    """Базовые веса и изменения по одному параметру."""
    base, found = Weights(), {"базовые веса": Weights()}
    values = {**{kind: (getattr(base, kind) / 2, getattr(base, kind) * 2) for kind in KINDS},
              "title_bonus": (1.0, 2.0, 3.0), "doubt": (0.25, 1.0), "half_life_hours": (12.0, 24.0, 96.0, None)}
    for parameter, options in values.items():
        for value in options:
            label = "без учета возраста" if value is None else f"{value:g} вместо {getattr(base, parameter):g}"
            found[f"{NAMES[parameter]}: {label}"] = replace(base, **{parameter: value})
    found["все веса равны 1"] = replace(base, **{kind: 1.0 for kind in KINDS})
    return found


def random_weights(count: int = RANDOM_SETS, seed: int = 0) -> list[Weights]:
    """Наборы, где меняются все параметры сразу: каждый умножен на случайное число от 0,5 до 2 (равномерно по
    логарифму)."""
    rng, base = random.Random(seed), Weights()
    return [replace(base, **{name: getattr(base, name) * 2 ** rng.uniform(-1, 1) for name in NAMES})
            for _ in range(count)]


class Reweighted:
    """M3 или M4 с другими весами. `find` один раз на ленту находит признаки (в M4 – связи) каждой новости и число
    сомнений в ней, для новых весов пересчитывается только балл."""

    def __init__(self, find: Callable[..., dict[str, tuple[list, int]]]):
        self.find = find
        self.found: dict[tuple, list] = {}

    def __call__(self, weights: Weights = Weights()) -> run.Method:
        def method(company, items, now, k=10):
            if (company.id, now) not in self.found:
                times = {item["id"]: item["published_at"] for item in items}
                rows = [(news_id, *found, times[news_id]) for news_id, found in self.find(company, items, now).items()]
                rows.sort(key=lambda row: row[0])
                self.found[company.id, now] = sorted(rows, key=lambda row: row[-1], reverse=True)
            balls = {news_id: link_score(found, weights) * weights.doubt ** doubts
                     * freshness(time, now, weights.half_life_hours)
                     for news_id, found, doubts, time in self.found[company.id, now]}
            return sorted(balls, key=balls.get, reverse=True)[:k]       # при равном балле порядок прежний: по времени
        return method


def lexical(k1: float = 1.5, b: float = 0.75, half_life: float | None = None) -> run.Method:
    """BM25 с другими параметрами, а с `half_life` – еще и со свежестью, как у M3."""
    def method(company, items, now, k=10):
        index, query = index_of(tuple(news_text(item) for item in items)), profile_query(company)
        usual, (index.k1, index.b) = (index.k1, index.b), (k1, b)              # индекс слов один на все варианты
        balls = [index.score(query, i) * freshness(item["published_at"], now, half_life)
                 for i, item in enumerate(items)]
        index.k1, index.b = usual
        order = sorted(((ball, item["published_at"], item["id"]) for ball, item in zip(balls, items)), reverse=True)
        return [news_id for ball, _, news_id in order[:k] if ball > 0]
    return method


def format_lexical(items, start, end, judged) -> list[str]:
    """nDCG@10 BM25 при всех сочетаниях `K1` и `B`."""
    methods, fresh = {f"{k1:g} {b:g}": lexical(k1, b) for k1 in K1 for b in B}, "со свежестью"
    methods[fresh] = lexical(half_life=Weights().half_life_hours)
    table = scores(run.rankings(items, start, end, methods), judged)
    return ["", "## Параметры BM25", "", "nDCG@10. В работе взяты обычные значения k1 = 1.5 и b = 0.75.", "",
            "| k1 | " + " | ".join(f"b = {b:g}" for b in B) + " |", "|---" * (len(B) + 1) + "|",
            *(f"| {k1:g} | " + " | ".join(f"{table[f'{k1:g} {b:g}'][0]:.3f}" for b in B) + " |" for k1 in K1), "",
            f"С множителем свежести, как у M3: {table[fresh][0]:.3f}."]


def by_rules(company, items, now) -> dict[str, tuple[list, int]]:
    return {match.news_id: (match.evidence, len(match.doubts)) for match in rank(company, items, now, k=len(items))}


def scores(ranked: dict, judged: dict) -> dict[str, tuple[float, float, float]]:
    """По каждому методу: nDCG@10, nDCG@10 только по оцененным новостям и доля оцененных среди первых десяти."""
    feeds = sorted(key for key in ranked if any(judged.get(key, {}).values()))
    mean = lambda values: sum(found := report.per_company(values, feeds)) / len(found)  # noqa: E731
    result = {}
    for method in next(iter(ranked.values())):
        lists = [(ranked[key][method], judged[key]) for key in feeds]
        result[method] = (mean([metrics.ndcg_at_k(ids, known, 10) for ids, known in lists]),
                          mean([metrics.ndcg_at_k([i for i in ids if i in known], known, 10) for ids, known in lists]),
                          mean([sum(i in known for i in ids[:10]) / max(len(ids[:10]), 1) for ids, known in lists]))
    return result


def format_random(title: str, several: list, baselines: dict[str, tuple]) -> str:
    """Разброс по случайным наборам весов и доля наборов, при которых метод лучше бейзлайна."""
    parts = []
    for column, note in ((0, "nDCG@10"), (1, "только по оцененным новостям")):
        values = [row[column] for row in several]
        cuts = quantiles(values, n=20)
        better = ", ".join(f"{sum(value > row[column] for value in values) / len(values):.0%} наборов выше, чем {name} "
                           f"({row[column]:.3f})" for name, row in baselines.items())
        parts.append(f"{note}: медиана {median(values):.3f}, 90% наборов от {cuts[0]:.3f} до {cuts[-1]:.3f}, {better}")
    return f"- {title}, {'; '.join(parts)}."


def analyse(name: str = "dev", db: Path | None = None, client=None) -> Path:
    items, start, end = load_set(report.SLICES / f"{name}.json", db)
    _, judged, _ = report.read_labeled(name)
    rules, lexical = Reweighted(by_rules), {}

    def bm25(company, window, now, k=10):
        if (company.id, now) not in lexical:
            lexical[company.id, now] = by_bm25(company, window, now, k=ALL)
        return lexical[company.id, now][:k]

    single, several = variants(), {f"случайный {i}": weights for i, weights in enumerate(random_weights())}
    families, depths, sizes, unchecked = {"M3": rules}, {}, {depth: [] for depth in DEPTHS}, {}
    if client is not None and not isinstance(client, OffClient):
        def by_model(check_quotes: bool) -> Reweighted:
            ranker = LinkRanker(client, depth=max(DEPTHS), check_quotes=check_quotes)
            return Reweighted(lambda company, window, now: {
                found.news_id: (found.links, len(found.doubts))
                for found in ranker.rank(company, window, now, k=ALL)})
        links = families["M4"] = by_model(check_quotes=True)

        def shallow(depth):
            def method(company, window, now, k=10):
                read = {*rules()(company, window, now, k=depth), *bm25(company, window, now, k=depth)}
                sizes[depth].append(len(read))
                return [news_id for news_id in links()(company, window, now, k=ALL) if news_id in read][:k]
            return method
        depths = {f"глубина {depth}": shallow(depth) for depth in DEPTHS}
        unchecked = {"M4 без проверки цитат": by_model(check_quotes=False)()}
    methods = {f"{family} {label}": reweighted(weights) for family, reweighted in families.items()
               for label, weights in (single | several).items()}
    methods |= {**depths, **unchecked, BM25: bm25, QUERY: run.METHODS[QUERY]}
    table = scores(run.rankings(items, start, end, methods, k=ALL), judged)

    lines = [f"# Чувствительность к параметрам: {name}", "", "## Веса", "",
             "| Изменение | " + " | ".join(f"{f} nDCG@10 | {f} только по оцененным" for f in families) + " |",
             "|---|" + "---|---|" * len(families)]
    for label in single:
        cells = [f"{value:.3f}" for family in families for value in table[f"{family} {label}"][:2]]
        lines.append(f"| {label} | {' | '.join(cells)} |")
    lines += ["", f"Все параметры меняются сразу, случайных наборов: {len(several)}, множители от 0,5 до 2.", ""]
    baselines = {method: table[method] for method in (BM25, QUERY)}
    lines += [format_random(f, [table[f"{f} {label}"] for label in several], baselines) for f in families]
    if depths:
        lines += ["", "## Глубина M4", "", "Кандидаты M4 – первые новости M3 и BM25, модель читает каждую.", "",
                  "| Новостей от M3 и от BM25 | запросов к модели на ленту | nDCG@10 | только по оцененным "
                  "| покрытие |",
                  "|---|---|---|---|---|"]
        for depth in DEPTHS:
            full, condensed, coverage = table[f"глубина {depth}"]
            lines.append(f"| {depth} | {sum(sizes[depth]) / len(sizes[depth]):.1f} | {full:.3f} | {condensed:.3f} "
                         f"| {coverage:.2f} |")
        lines += ["", "## Проверка цитат M4", "", "| Метод | nDCG@10 | только по оцененным | покрытие |",
                  "|---|---|---|---|"]
        for method in ("M4 базовые веса", *unchecked, "M3 базовые веса"):
            full, condensed, coverage = table[method]
            lines.append(f"| {method} | {full:.3f} | {condensed:.3f} | {coverage:.2f} |")
    lines += format_lexical(items, start, end, judged)
    path = report.RESULTS / f"{name}-sensitivity.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


if __name__ == "__main__":
    print(analyse(client=make_client()).read_text(encoding="utf-8"))
