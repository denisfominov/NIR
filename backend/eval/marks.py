"""Помогают ли отметки «полезно», «средне», «неважно». Пишет `results/marks.md`, база новостей и модель не нужны.

    uv run python -m backend.eval.marks

Отметками считаются оценки человека за 24–25 декабря: 2 и 3 – полезно, 1 – средне, 0 – неважно. Вес факта меняется тем
же правилом, что в сервисе (`feedback.weights_of`, `feed.by_feedback`). Сравнивается порядок оцененных новостей, которые
в отметки не вошли: новости 25 декабря по отметкам за 24-е и случайные отметки, от трех до восьми на компанию. Баллы,
факты и ответы модели взяты из ленты сервиса и лежат в `results/marks.json`.
"""

import json
import random

from backend.eval import metrics, order, report
from backend.service import feed, feedback

SAVED = report.RESULTS / "marks.json"
SECOND_DAY, DRAWS = "2026-12-24T21:00:00+00:00", 40
GRADES = {0: "useless", 1: "medium", 2: "useful", 3: "useful"}


def ndcg(news: list[dict], marks: list[dict], grades: dict[str, int]) -> float:
    """nDCG@10 новостей `news`, если пользователь отметил новости `marks`."""
    weights = feedback.weights_of([(one["facts"], GRADES[grades[one["id"]]]) for one in marks])
    entries = [{"id": one["id"], "score": one["score"], "why": [{"fact": fact} for fact in one["facts"]]}
               for one in news]
    ranked = feed.by_context(feed.by_feedback(entries, weights), {one["id"]: one["context"] for one in news})
    return metrics.ndcg_at_k([one["id"] for one in ranked], {one["id"]: grades[one["id"]] for one in news}, 10)


def differ(news: list[dict], grades: dict[str, int]) -> bool:
    """Есть ли что упорядочивать: хотя бы три новости с разными оценками."""
    return len(news) >= 3 and len({grades[one["id"]] for one in news}) > 1


def by_day(news: list[dict], grades: dict[str, int]) -> tuple[float, float] | None:
    first, second = ([one for one in news if (one["at"] >= SECOND_DAY) == later] for later in (False, True))
    return (ndcg(second, [], grades), ndcg(second, first, grades)) if differ(second, grades) else None


def by_chance(news: list[dict], grades: dict[str, int], count: int) -> tuple[float, float] | None:
    """Среднее по случайным наборам из `count` отметок, остальные новости упорядочиваются."""
    rng, found = random.Random(count), []
    for _ in range(DRAWS):
        mixed = rng.sample(news, len(news))
        if differ(mixed[count:], grades):
            found.append((ndcg(mixed[count:], [], grades), ndcg(mixed[count:], mixed[:count], grades)))
    return tuple(sum(values) / len(found) for values in zip(*found)) if found else None


def write() -> str:
    saved, grades = json.loads(SAVED.read_text(encoding="utf-8")), order.human()
    rows = [("отметки за 24.12, новости 25.12", lambda cid: by_day(saved[cid], grades[cid]))]
    rows += [(f"{count} случайных отметок", lambda cid, count=count: by_chance(saved[cid], grades[cid], count))
             for count in (3, 5, 8)]
    lines = ["# Отметки пользователя, новости 24–25.12.2026", "",
             f"Компаний {len(saved)}, новостей с оценкой человека {sum(map(len, saved.values()))}.", "",
             "| Что отмечено | Компаний | Без отметок | С отметками | Разность (95% интервал) | p | Лучше | Хуже |",
             "|---" * 8 + "|"]
    for name, measure in rows:
        without, taught = zip(*filter(None, map(measure, saved)))
        diff, low, high = metrics.paired_bootstrap_difference(taught, without)
        gains = [new - old for new, old in zip(taught, without)]
        p = report._p(metrics.paired_permutation_test(taught, without))
        lines.append(f"| {name} | {len(gains)} | {sum(without) / len(gains):.3f} | {sum(taught) / len(gains):.3f} | "
                     f"{diff:+.3f} ({low:+.3f}…{high:+.3f}) | {p} | {sum(gain > 1e-9 for gain in gains)} | "
                     f"{sum(gain < -1e-9 for gain in gains)} |")
    text = "\n".join([*lines, ""])
    SAVED.with_suffix(".md").write_text(text, encoding="utf-8")
    return text


if __name__ == "__main__":
    print(write())
