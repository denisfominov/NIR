"""Проверка на утечки данных: не попало ли в расчет то, чего на его момент знать нельзя. Пишет `results/leaks.md`.

    uv run python -m backend.eval.leaks                                  # по сохраненным данным, база не нужна
    NEWS_DB_PATH=news-eval.db uv run python -m backend.eval.leaks find test   # подозрительные новости из базы

Проверяются четыре вида утечек. Будущее: у новости взят текст, который вышел или был скачан после конца окна, поэтому
сравнения пересчитываются без таких новостей. Общие новости: одна и та же новость в настройке и в проверке. Подбор:
судья откалиброван на одних компаниях, а проверяется на других, и новости у них не должны совпадать. Ошибка расчета:
если перемешать оценки внутри каждой компании, преимущество сервиса должно исчезнуть.
"""

import json
import re
import sys
from contextlib import closing
from datetime import datetime

import numpy as np

from backend.eval import analogs, calibrated, fit, labels, metrics, report, service_check
from backend.eval.slice import read_manifest
from backend.news.store import connect

SAVED = report.RESULTS / "leaks.json"
SHUFFLES = 300


def find(part: str) -> None:
    """Новости окна, текст которых вышел или скачан после его конца."""
    manifest = read_manifest(report.SLICES / "test.json")
    start, end = (service_check.START, service_check.END) if part == "service" else (
        datetime.fromisoformat(manifest[edge]) for edge in ("start", "end"))
    query = ("SELECT i.id FROM news_items i LEFT JOIN news_groups g ON g.id = i.group_id "
             "LEFT JOIN bodies b ON b.item_id = i.id AND b.text != '' "
             "WHERE (i.group_id IS NULL OR g.main_item_id = i.id) "
             "AND COALESCE(g.first_seen, i.published_at, i.fetched_at) >= ? "
             "AND COALESCE(g.first_seen, i.published_at, i.fetched_at) < ? AND {} >= ? ORDER BY 1")
    edges = (start.isoformat(), end.isoformat(), end.isoformat())
    with closing(connect()) as conn:
        text, page = ([row[0] for row in conn.execute(query.format(moment), edges)]
                      for moment in ("COALESCE(i.published_at, i.fetched_at)", "b.fetched_at"))
    data = json.loads(SAVED.read_text(encoding="utf-8")) if SAVED.exists() else {}
    data[part] = {"text": text, "page": page}
    SAVED.write_text(json.dumps(data, ensure_ascii=False) + "\n", encoding="utf-8")


def feeds() -> dict[str, tuple[dict, dict, list[tuple[str, str]]]]:
    """Ленты, оценки обоих судей и сравнения, на которых держатся выводы."""
    test = {cid: found for (cid, _), found in report.read_runs("test")["methods"].items()}
    saved = json.loads(calibrated.SAVED.read_text(encoding="utf-8"))
    rivals = json.loads(analogs.SAVED.read_text(encoding="utf-8"))
    old = {cid: {} for cid in rivals["tops"]}
    for key, grade in rivals["old"].items():
        old[key.split("/")[0]][key.split("/")[1]] = grade or 0
    return {"test": (test, {"основной": {cid: found for (cid, _), found in report.read_labeled("test")[1].items()},
                            "откалиброванный": calibrated.graded(saved["test"], test)},
                     [(report.LLM_METHOD, analogs.WORDS)]),
            "service": (rivals["tops"], {"основной": old,
                                         "откалиброванный": calibrated.graded(rivals["new"], rivals["tops"])},
                        [(analogs.OURS, analogs.WORDS), (analogs.OURS, "прямой выбор LLM")])}


def without(tops: dict, grades: dict, way: str, dropped: set[str]) -> list[float]:
    """nDCG@10 по компаниям, если новостей `dropped` не было вовсе."""
    return [metrics.ndcg_at_k([one for one in tops[cid][way] if one not in dropped],
                              {one: grade for one, grade in grades[cid].items() if one not in dropped}, 10)
            for cid in tops]


def future(data: dict) -> list[str]:
    lines = ["| Сравнение | Судья | Как в отчете | p | Без подозрительных новостей | p |", "|---" * 6 + "|"]
    for part, (tops, judges, versus) in feeds().items():
        dropped = set(data[part]["text"]) | set(data[part]["page"])
        for one, other in versus:
            for name, grades in judges.items():
                cells = []
                for gone in (set(), dropped):
                    ours, theirs = (without(tops, grades, way, gone) for way in (one, other))
                    diff, low, high = metrics.paired_bootstrap_difference(ours, theirs)
                    p = report._p(metrics.paired_permutation_test(ours, theirs))
                    cells.append(f"{diff:+.3f} ({low:+.3f}…{high:+.3f}) | {p}")
                lines.append(f"| {calibrated.TITLES[part]}: {one} и {other} | {name} | {' | '.join(cells)} |")
    return lines


def words(title: str) -> str:
    return " ".join(sorted(set(re.findall(r"[а-яa-z0-9]{3,}", title.lower().replace("ё", "е")))))


def repeated() -> tuple[int, int, int]:
    """Сколько новостей test повторяют заголовок новости dev, сколько из них в первых десятках и сколько там всего."""
    known = {words(item["title"]) for item in read_manifest(report.SLICES / "dev.json")["items"]}
    test = read_manifest(report.SLICES / "test.json")["items"]
    same = {item["id"] for item in test if words(item["title"]) in known}
    shown = {one for found in report.read_runs("test")["methods"].values() for top in found.values() for one in top}
    return len(same), len(same & shown), len(shown)


def judge_apart() -> list[tuple[int, tuple[float, float, float]]]:
    """На сколько каппа откалиброванного судьи выше на отложенных компаниях: все пары и пары без новостей, которые есть
    у компаний настройки."""
    saved = json.loads(calibrated.SAVED.read_text(encoding="utf-8"))
    held = {row["company"]: row["held"] for row in fit.read()}
    pairs = [(name, cid, one, old, human) for name in ("dev", "test")
             for cid, one, old, human in labels.judge_and_human(report.LABELS / name)]
    pairs += [("fit", row["company"], row["news_id"], saved["old"].get(f"fit/{row['company']}/{row['news_id']}"),
               row["grade"]) for row in fit.read()]
    tuned = {one for _, cid, one, *_ in pairs if not held[cid]}
    rows = [(one in tuned, {"company": cid, "old": old, "human": human, "new": calibrated.step(score)})
            for name, cid, one, old, human in pairs
            if held[cid] and old is not None and (score := saved["human"].get(f"{name}/{cid}/{one}")) is not None]
    apart = [row for shared, row in rows if not shared]
    return [(len(found), calibrated.closer(found)) for found in ([row for _, row in rows], apart)]


def shuffled() -> dict[str, float]:
    """Средний nDCG@10 лент 22–23 декабря, если оценки внутри каждой компании перемешать."""
    tops, judges, _ = feeds()["service"]
    grades, rng = judges["откалиброванный"], np.random.default_rng(0)
    found = {analogs.OURS: [], analogs.WORDS: []}
    for _ in range(SHUFFLES):
        mixed = {cid: dict(zip(known, rng.permutation(list(known.values())))) for cid, known in grades.items()}
        for way, scores in found.items():
            scores.append(np.mean(without(tops, mixed, way, set())))
    return {way: float(np.mean(scores)) for way, scores in found.items()}


def write() -> str:
    data = json.loads(SAVED.read_text(encoding="utf-8"))
    counts = "; ".join(f"{calibrated.TITLES[part]}: текст вышел позже у {len(found['text'])}, страница скачана позже у "
                       f"{len(found['page'])}" for part, found in data.items())
    same, shown, total = repeated()
    (every, all_gap), (apart, gap) = judge_apart()
    mixed = shuffled()
    text = "\n".join(["# Проверка на утечки данных", "",
                      "## Текст из будущего", "", f"{counts}.", "", *future(data), "",
                      "## Общие новости", "", f"Заголовок из dev повторяют новости test: {same}, в первых десятках "
                      f"{shown} из {total}.", "", "## Калибровка судьи", "",
                      f"Каппа выше, чем у основного судьи: на {every} парах отложенных компаний на {all_gap[0]:.2f} "
                      f"({all_gap[1]:.2f}…{all_gap[2]:.2f}), на {apart} парах без новостей компаний настройки на "
                      f"{gap[0]:.2f} ({gap[1]:.2f}…{gap[2]:.2f}).", "", "## Перемешанные оценки", "",
                      f"nDCG@10 сервиса {mixed[analogs.OURS]:.3f}, BM25 {mixed[analogs.WORDS]:.3f}, "
                      f"{SHUFFLES} перемешиваний.", ""])
    SAVED.with_suffix(".md").write_text(text, encoding="utf-8")
    return text


if __name__ == "__main__":
    find(sys.argv[2]) if sys.argv[1:2] == ["find"] else print(write())
