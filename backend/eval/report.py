"""Таблицы эксперимента по файлам репозитория: манифест среза, разметка и сохраненная выдача методов.

Здесь нет обращений к базе новостей и к моделям. `backend/eval/run.py` прогоняет методы и сохраняет первые 10 новостей
каждой ленты в `results/<набор>-runs.json` (только id: тексты принадлежат изданиям), а этот модуль считает по ним
метрики. Поэтому таблицы из `results/` можно проверить на чистой копии репозитория:

    uv run python -m backend.eval.run report --set test --from-runs
"""

import json
from collections import Counter
from datetime import datetime
from itertools import combinations
from pathlib import Path

import numpy as np

from backend.config import REPO_ROOT
from backend.eval import labels, metrics
from backend.eval.slice import read_manifest, weeks

SLICES = REPO_ROOT / "data" / "slices"
LABELS = REPO_ROOT / "data" / "labels"
RESULTS = REPO_ROOT / "results"

REFERENCE = "M3 профиль"
LLM_METHOD = "M4 связи LLM"
LEARNED_METHOD = "M5 обученные веса"


def read_runs(name: str) -> dict:
    runs = json.loads((RESULTS / f"{name}-runs.json").read_text(encoding="utf-8"))
    for part in ("methods", "ablation"):
        runs[part] = {tuple(feed.split("/")): {method: ids.split() for method, ids in by_method.items()}
                      for feed, by_method in runs[part].items()}
    runs["named"] = {cid: ids.split() for cid, ids in runs["named"].items()}
    return runs


def read_labeled(name: str, folder: Path | None = None) -> tuple[dict, dict, int]:
    """Манифест среза, разметка по лентам и число размеченных пар – все из файлов репозитория."""
    manifest = read_manifest(SLICES / f"{name}.json")
    by_company = {path.stem: labels.read_labels(path) for path in sorted((folder or LABELS / name).glob("*.csv"))}
    start, end = datetime.fromisoformat(manifest["start"]), datetime.fromisoformat(manifest["end"])
    return manifest, week_labels(manifest["items"], start, end, by_company), sum(map(len, by_company.values()))


def week_labels(items, start, end, judged: dict[str, dict[str, int]]) -> dict[tuple[str, str], dict[str, int]]:
    """Разметка компании, разложенная по неделям: в идеальную ленту недели идут только новости этой недели."""
    week = {}
    for week_start, week_end in weeks(start, end):
        for item in items:
            if week_start.isoformat() <= item["published_at"] < week_end.isoformat():
                week[item["id"]] = f"{week_end:%Y-%m-%d}"
    split = {}
    for cid, grades in judged.items():
        for news_id, grade in grades.items():
            if news_id in week:
                split.setdefault((cid, week[news_id]), {})[news_id] = grade
    return split


def important(grades: dict[str, int]) -> int:
    return sum(grade >= metrics.RELEVANT_FROM for grade in grades.values())


def evaluate(ranked: dict, judged: dict) -> dict[str, dict]:
    """Метрики по методам на лентах, где есть хотя бы одна размеченная новость с оценкой выше 0."""
    feeds = sorted(key for key in ranked if any(judged.get(key, {}).values()))
    grades = [judged[key] for key in feeds]
    table = {}
    for method in next(iter(ranked.values())):
        tops = [ranked[key][method][:10] for key in feeds]
        rated = [{news_id: known[news_id] for news_id in top if news_id in known} for top, known in zip(tops, grades)]
        table[method] = {
            "feeds": feeds,
            "nDCG@10": [metrics.ndcg_at_k(top, known, 10) for top, known in zip(tops, grades)],
            "nDCG@5": [metrics.ndcg_at_k(top, known, 5) for top, known in zip(tops, grades)],
            "P@10": [metrics.precision_at_k(top, known, 10) for top, known in zip(tops, grades)],
            "покрытие": [len(found) / max(len(top), 1) for top, found in zip(tops, rated)],
            "важные": (sum(map(important, rated)), sum(map(important, grades))),
        }
    return table


def per_company(values: list[float], feeds: list[tuple]) -> list[float]:
    """Средняя метрика каждой компании по ее неделям. Недели одной компании не независимы, поэтому интервал и тест
    считаются по компаниям, а не по лентам."""
    grouped: dict[str, list[float]] = {}
    for value, (cid, _) in zip(values, feeds):
        grouped.setdefault(cid, []).append(value)
    return [sum(found) / len(found) for _, found in sorted(grouped.items())]


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _p(value: float) -> str:
    """10 000 перестановок не отличают p = 0,0001 от нуля, поэтому маленькие значения не округляются до 0.000."""
    return "< 0.001" if value < 0.001 else f"{value:.3f}"


def compare(table: dict[str, dict], reference: str) -> dict[str, tuple[float, float, float, float]]:
    """Разность nDCG@10 каждого метода с `reference`: среднее, границы 95% интервала по парному бутстрепу и p-value
    парного перестановочного теста с поправкой Холма на число сравнений."""
    base = per_company(table[reference]["nDCG@10"], table[reference]["feeds"])
    others = {method: per_company(row["nDCG@10"], row["feeds"]) for method, row in table.items()
              if method != reference and row["nDCG@10"]}
    p_values = metrics.holm({method: metrics.paired_permutation_test(values, base)
                             for method, values in others.items()})
    return {method: (*metrics.paired_bootstrap_difference(values, base), p_values[method])
            for method, values in others.items()}


def format_table(table: dict[str, dict], reference: str = REFERENCE) -> str:
    """Средние по компаниям, бутстреп-интервал и сравнение с `reference`. «Важных в десятке» – сколько новостей с
    оценкой 2–3 увидит аналитик, если прочитает первые 10 новостей каждой ленты, из всех таких новостей разметки."""
    versus = compare(table, reference)
    lines = [f"| Метод | nDCG@10 | 95% интервал | nDCG@5 | P@10 | важных в десятке | покрытие | разность с {reference} "
             "(95% интервал) | p, Холм |", "|---|---|---|---|---|---|---|---|---|"]
    for method, row in table.items():
        ndcg = per_company(row["nDCG@10"], row["feeds"])
        low, high = metrics.bootstrap_interval(ndcg) if ndcg else (0.0, 0.0)
        top5, precision, coverage = (_mean(per_company(row[metric], row["feeds"]))
                                     for metric in ("nDCG@5", "P@10", "покрытие"))
        found, total = row["важные"]
        difference = "– | –"
        if method in versus:
            diff, d_low, d_high, p = versus[method]
            difference = f"{diff:+.3f} ({d_low:+.3f}…{d_high:+.3f}) | {_p(p)}"
        lines.append(f"| {method} | {_mean(ndcg):.3f} | {low:.3f}–{high:.3f} | {top5:.3f} | {precision:.3f} "
                     f"| {found} из {total} | {coverage:.2f} | {difference} |")
    return "\n".join(lines)


def format_versus(table: dict[str, dict], method: str = LLM_METHOD) -> str:
    """Разность `method` со всеми остальными: таблица выше сравнивает методы только с M3."""
    if method not in table:
        return ""
    parts = [f"{other} {-diff:+.3f} ({-high:+.3f}…{-low:+.3f}, p {'' if p < 0.001 else '= '}{_p(p)})"
             for other, (diff, low, high, p) in compare(table, method).items()]
    return (f"Разность nDCG@10 {method} с остальными методами (95% интервал, p с поправкой Холма): "
            f"{'; '.join(parts)}.\n\n")


def format_gains(runs: dict, judged: dict) -> str:
    """nDCG@10 при другой форме выигрыша: 2^оценка − 1, где важная новость весит втрое или всемеро больше фоновой, и
    1 за любую оценку от 1. Показывает, зависит ли порядок методов от шкалы."""
    forms = {"2^оценка − 1": lambda grade: 2 ** grade - 1, "1 за любую оценку от 1": lambda grade: min(grade, 1)}
    values = {}
    for form, gain in forms.items():
        changed = {feed: {news_id: gain(grade) for news_id, grade in known.items()} for feed, known in judged.items()}
        values[form] = {method: per_company(row["nDCG@10"], row["feeds"])
                        for method, row in evaluate(runs["methods"], changed).items()}
    lines = [f"| Метод | {' | '.join(forms)} |", "|---" * (len(forms) + 1) + "|"]
    lines += [f"| {method} | {' | '.join(f'{_mean(found[method]):.3f}' for found in values.values())} |"
              for method in next(iter(values.values()))]
    for method, other in ((REFERENCE, "M1 BM25"), (LLM_METHOD, REFERENCE), (LLM_METHOD, "M1 BM25")):
        if all(name in found and found[name] for found in values.values() for name in (method, other)):
            versus = [metrics.paired_bootstrap_difference(found[method], found[other]) for found in values.values()]
            lines.append(f"| разность {method} и {other} | "
                         + " | ".join("{:+.3f} ({:+.3f}…{:+.3f})".format(*found) for found in versus) + " |")
    return "\n".join(lines)


def format_ablation(runs: dict, judged: dict) -> str:
    """Варианты каждого метода сравниваются с самим методом: варианты M3 с M3, варианты M4 с M4, варианты M5 с M5."""
    tables = []
    for reference in (REFERENCE, LLM_METHOD, LEARNED_METHOD):
        variants = {feed: {reference: by_method[reference],
                           **{name: ids for name, ids in runs["ablation"][feed].items() if name[:3] == reference[:3]}}
                    for feed, by_method in runs["methods"].items() if reference in by_method}
        if variants and len(next(iter(variants.values()))) > 1:
            tables.append(format_table(evaluate(variants, judged), reference))
    return "\n\n".join(tables)


def detectable(name: str, table: dict[str, dict], reference: str = REFERENCE) -> str:
    """Наименьшая различимая разность с методом сравнения. Считается только по dev, до test, и сохраняется: на test
    отчет приводит число, посчитанное по dev. Мощность, посчитанная по тем же результатам test, лишь пересказала бы
    p-value."""
    path = RESULTS / "detectable.json"
    if name == "dev":
        reference_ndcg = per_company(table[reference]["nDCG@10"], table[reference]["feeds"])
        found = {method: metrics.detectable_difference(per_company(row["nDCG@10"], row["feeds"]), reference_ndcg)
                 for method, row in table.items() if method != reference and row["nDCG@10"]}
        found = {method: value for method, value in found.items() if value == value}     # без nan
        path.write_text(json.dumps({"companies": len(reference_ndcg), "values": found}, ensure_ascii=False, indent=1),
                        encoding="utf-8")
    elif path.exists():
        found = json.loads(path.read_text(encoding="utf-8"))["values"]
    else:
        return ""
    if not found:
        return ""
    return (f"Наименьшая разность nDCG@10 с {reference}, которую парное сравнение по компаниям заметит с мощностью "
            f"80% (α = 0,05), по разбросу разностей на dev{' до test' if name != 'dev' else ''}: " +
            ", ".join(f"{method} {value:.3f}" for method, value in found.items()) + ".\n\n")


def format_importance(judged: dict, named_news: dict[str, list[str]]) -> str:
    """Сколько важных новостей в разметке и в скольких из них компания не названа: такие новости оповещения по
    упоминаниям пропустят."""
    feeds = [grades for grades in judged.values() if any(grades.values())]
    found = [(cid, news_id) for (cid, _), grades in judged.items() for news_id, grade in grades.items()
             if grade >= metrics.RELEVANT_FROM]
    if not found:
        return "Важных новостей (оценка 2–3) в разметке нет."
    unnamed = sum(news_id not in named_news.get(cid, ()) for cid, news_id in found)
    ideal = sum(min(important(grades), 10) for grades in feeds) / 10 / len(feeds)
    return (f"Важных новостей (оценка 2–3): {len(found)}, лент хотя бы с одной такой новостью: "
            f"{sum(important(grades) > 0 for grades in feeds)} из {len(feeds)}, P@10 идеальной ленты: {ideal:.3f}. "
            f"Компания не названа в {unnamed} из {len(found)} важных новостей ({unnamed / len(found):.0%}).")


def format_groups(table: dict[str, dict], named: dict[str, int]) -> str:
    """nDCG@10 отдельно для половины компаний, которых называют в новостях чаще, и половины, которых реже. Деление
    по рангу, а не по порогу: у многих компаний почти нет упоминаний, и порог по медиане мог бы оставить одну группу
    пустой. Оповещения по упоминаниям должны проигрывать там, где компанию называют редко."""
    if len(named) < 2:
        return ""
    order = sorted(named, key=lambda cid: (named[cid], cid))
    rarely, often = set(order[:len(order) // 2]), set(order[len(order) // 2:])
    span = lambda group: f"{min(named[c] for c in group)}–{max(named[c] for c in group)}"  # noqa: E731
    lines = [f"| Метод | называют часто (компаний: {len(often)}, новостей с названием: {span(often)}) | "
             f"называют редко (компаний: {len(rarely)}, новостей с названием: {span(rarely)}) |", "|---|---|---|"]
    for method, row in table.items():
        companies = sorted({cid for cid, _ in row["feeds"]})
        by_company = dict(zip(companies, per_company(row["nDCG@10"], row["feeds"])))
        parts = []
        for group in (often, rarely):
            values = [value for cid, value in by_company.items() if cid in group]
            parts.append(f"{_mean(values):.3f}" if values else "–")
        lines.append(f"| {method} | {parts[0]} | {parts[1]} |")
    return "\n".join(lines)


def format_gaps(manifest: dict) -> str:
    """Перерывы в сборе из манифеста среза."""
    gaps = manifest.get("gaps", [])
    if not gaps:
        return "Перерывов в сборе дольше 45 минут нет."
    hours = sum((datetime.fromisoformat(b) - datetime.fromisoformat(a)).total_seconds() for a, b in gaps) / 3600
    spans = ", ".join(f"{datetime.fromisoformat(a):%d.%m %H:%M} – {datetime.fromisoformat(b):%d.%m %H:%M}"
                      for a, b in gaps)
    lost = sorted(manifest.get("hours_lost", {}).items(), key=lambda pair: -pair[1])
    by_feed = ", ".join(f"{feed} {value:g}" for feed, value in lost if value)
    return (f"Перерывы в сборе дольше 45 минут ({hours:.0f} ч, UTC): {spans}."
            + (f" Часов без сбора по лентам: {by_feed}." if by_feed else ""))


KIND_NAMES = {"name": "компания", "term": "продукт или сырье", "topic": "тема", "industry": "отрасль",
              "geo": "география"}
SOURCES = {"both": "M3 и BM25", "m3": "только M3", "bm25": "только BM25"}
REASONS = {"quote_not_found": "цитаты нет в тексте", "quote_word_form": "те же слова в другой форме",
           "quote_short": "цитата короче трех знаков", "name_not_in_quote": "для факта «компания» в цитате нет имени",
           "unknown_fact": "нет такого факта", "format": "неверный формат"}


def format_links(m4: dict) -> str:
    """Модель, версия промпта и разбор связей M4: причины отказов, виды принятых связей, откуда кандидаты."""
    if not m4:
        return "Методы на языковой модели не запускались (LLM_BACKEND=off).\n"
    stats = Counter(m4["stats"])
    rejected = sum(count for key, count in stats.items() if key.startswith("rejected_"))
    lines = [f"## Проверка цитат M4\n\nМодель: {m4['model']}, промпт {m4['prompt']}. Кандидатов {stats['news']}, "
             f"ошибок сервера модели (новость пропущена): {stats['model_errors']}. Модель предложила "
             f"{stats['proposed']} связей, проверку не прошли {rejected} "
             f"({rejected / (stats['proposed'] or 1):.0%}).\n",
             "| Причина отказа | Связей |", "|---|---|"]
    lines += [f"| {text} | {stats['rejected_' + reason]} |" for reason, text in REASONS.items()]
    lines += ["", "Принятые связи по виду факта: " + ", ".join(f"{text} {stats['kept_' + kind]}"
                                                            for kind, text in KIND_NAMES.items()) + ".", "",
              "| Откуда кандидат | Кандидатов | С принятой связью |", "|---|---|---|"]
    lines += [f"| {text} | {stats['candidates_' + source]} | {stats['linked_' + source]} |"
              for source, text in SOURCES.items()]
    return "\n".join(lines) + "\n"


def format_second(name: str, runs: dict, judged: dict) -> str:
    """Те же методы по оценкам второй модели-судьи: зависит ли порядок методов от того, кто размечал."""
    second = read_labeled(name, LABELS / "second" / name)[1]
    both = [(grade, second[feed][news_id]) for feed, grades in judged.items() for news_id, grade in grades.items()
            if news_id in second.get(feed, {})]
    if not both:
        return ""
    tables = [evaluate(runs["methods"], grades) for grades in (judged, second)]
    ndcg = [{method: _mean(per_company(row["nDCG@10"], row["feeds"])) for method, row in table.items()}
            for table in tables]
    order = [(ndcg[0][a] > ndcg[0][b]) == (ndcg[1][a] > ndcg[1][b]) for a, b in combinations(ndcg[0], 2)]
    marked = [{i for i, pair in enumerate(both) if pair[judge] >= metrics.RELEVANT_FROM} for judge in (0, 1)]
    lines = [f"## Вторая модель-судья\n\nПар с оценками обеих моделей: {len(both)}, каппа с квадратичными весами "
             f"{labels.cohen_kappa(*zip(*both)):.2f}, оценки совпали у {sum(a == b for a, b in both) / len(both):.0%}. "
             f"Важных новостей (оценка 2–3) у первой модели {len(marked[0])}, у второй {len(marked[1])}, общих "
             f"{len(marked[0] & marked[1])}. В одном порядке по nDCG@10 стоят {sum(order)} из {len(order)} пар "
             "методов.\n",
             f"| Метод | nDCG@10, первая модель | nDCG@10, вторая | разность с {REFERENCE} по второй (95% интервал) | "
             "p, Холм |", "|---" * 5 + "|"]
    versus = compare(tables[1], REFERENCE)
    for method in ndcg[0]:
        diff, low, high, p = versus.get(method, (0, 0, 0, 1))
        difference = f"{diff:+.3f} ({low:+.3f}…{high:+.3f}) | {_p(p)}" if method in versus else "– | –"
        lines.append(f"| {method} | {ndcg[0][method]:.3f} | {ndcg[1][method]:.3f} | {difference} |")
    return "\n".join(lines) + "\n\n"


def write(name: str) -> Path:
    """Отчет `results/<набор>.md` по сохраненной выдаче методов, разметке и манифесту."""
    runs, (manifest, judged, pairs) = read_runs(name), read_labeled(name)
    table = evaluate(runs["methods"], judged)
    feeds = len(next(iter(table.values()))["feeds"])
    empty = sum(1 for grades in judged.values() if grades and not any(grades.values()))
    week_ends = ", ".join(f"{week[8:]}.{week[5:7]}" for week in sorted({week for _, week in runs["methods"]}))
    text = (f"# Результаты: {name}\n\nНовостей: {manifest['count']}, размеченных пар: {pairs}. Ленты строятся на конец "
            f"каждой недели ({week_ends}). Лент «компания × неделя» в оценке: {feeds}, исключено лент без "
            f"релевантных новостей: {empty}. {format_importance(judged, runs['named'])} {format_gaps(manifest)}\n\n"
            f"{format_table(table)}\n\n{format_versus(table)}{detectable(name, table)}"
            f"## Другая форма выигрыша в nDCG@10\n\n{format_gains(runs, judged)}\n\n"
            f"## Абляция\n\n{format_ablation(runs, judged)}\n\n"
            f"## Компании, которых называют часто и редко\n\n"
            f"{format_groups(table, {cid: len(ids) for cid, ids in runs['named'].items()})}\n\n"
            f"{format_second(name, runs, judged)}"
            f"{format_links(runs['m4'])}")
    if runs["m5"]:
        text += f"\n## M5: обучение на dev\n\n{runs['m5']}"
    path = RESULTS / f"{name}.md"
    path.write_text(text, encoding="utf-8")
    return path


def format_methods_by_human(name: str, pairs: list[tuple[str, str, int, int]]) -> str:
    """Средняя оценка человека и судьи у новостей из первой десятки каждого метода: видно, не завышает ли судья оценки
    какому-то методу. Сравнивать по ней сами методы нельзя, на метод приходится всего 15–30 пар."""
    ranked = read_runs(name)["methods"]
    lines = ["Новости выборки, которые метод поставил в первую десятку:\n",
             "| Метод | новостей | средняя оценка человека | средняя оценка судьи |", "|---" * 4 + "|"]
    for method in next(iter(ranked.values())):
        shown = {(cid, news_id) for (cid, _), feed in ranked.items() for news_id in feed[method]}
        grades = [(judged, human) for cid, news_id, judged, human in pairs if (cid, news_id) in shown]
        if grades:
            judged, human = map(_mean, zip(*grades))
            lines.append(f"| {method} | {len(grades)} | {human:.2f} | {judged:.2f} |")
    return "\n".join(lines)


def format_notes(name: str, titles: dict[str, str]) -> str:
    """Заметки человека к парам выборки рядом с оценкой и пояснением судьи и с местом новости в первых десятках методов:
    по ним видно, кто ошибся – судья, правило метода или профиль. Сначала пары, где оценки расходятся сильнее."""
    path = RESULTS / f"{name}-runs.json"
    ranked = read_runs(name)["methods"] if path.exists() else {}
    found = []
    for path in sorted((LABELS / f"{name}-check").glob("*.csv")):
        judged = {row["news_id"]: row for row in labels.read_rows(LABELS / name / path.name)}
        for row in labels.read_rows(path):
            if not row["note"].strip() or not judged.get(row["news_id"], {}).get("grade"):
                continue
            other = judged[row["news_id"]]
            places = [f"{method} – {feed[method].index(row['news_id']) + 1}" for (cid, _), feed in ranked.items()
                      if cid == path.stem for method in feed if row["news_id"] in feed[method]]
            found.append((-abs(int(row["grade"]) - int(other["grade"])),
                          f"- {path.stem}, человек {row['grade']}, судья {other['grade']}: "
                          f"{titles.get(row['news_id'], row['news_id'])}\n"
                          f"  - человек: {' '.join(row['note'].split())}\n"
                          f"  - судья: {' '.join(other['note'].removeprefix('модель: ').split()) or 'без пояснения'}\n"
                          f"  - место в десятках: {', '.join(places) or 'нет ни в одной'}"))
    return "\n".join(text for _, text in sorted(found, key=lambda pair: pair[0])) or "нет"


def agreement(name: str, draws: int = 2000) -> Path:
    """Согласие судьи с человеком на выборке проверки: каппа Коэна, ее 95% интервал (бутстреп по компаниям, как у
    метрик), таблица оценок, средние оценки по методам, заголовки пар, где оценки разошлись на 2 и больше, и заметки."""
    pairs = labels.judge_and_human(LABELS / name)
    asked = sum(len(labels.read_rows(path)) for path in (LABELS / f"{name}-check").glob("*.csv"))
    if not pairs or len(pairs) < asked:               # согласие по части выборки нельзя принять за итог
        raise ValueError(f"в data/labels/{name}-check оценено человеком {len(pairs)} пар из {asked}, нужны все")
    by_company = {}
    for cid, _, judged, human in pairs:
        by_company.setdefault(cid, []).append((judged, human))
    groups, rng = list(by_company.values()), np.random.default_rng(0)

    def kappa(chosen, quadratic=True):
        return labels.cohen_kappa(*zip(*(pair for i in chosen for pair in groups[i])), quadratic=quadratic)

    everyone, border = range(len(groups)), metrics.RELEVANT_FROM
    low, high = np.percentile([kappa(rng.integers(len(groups), size=len(groups))) for _ in range(draws)], [2.5, 97.5])
    judged, human = zip(*(pair for group in groups for pair in group))
    counts = Counter(zip(judged, human))
    titles = {item["id"]: item["title"] for item in read_manifest(SLICES / f"{name}.json")["items"]}
    lines = [f"# Согласие судьи и человека: {name}\n",
             f"Пар: {len(pairs)}, компаний: {len(groups)}. Каппа с квадратичными весами "
             f"{kappa(everyone):.2f}, 95% интервал {low:.2f}–{high:.2f}, простая каппа "
             f"{kappa(everyone, quadratic=False):.2f}. Оценки совпали у "
             f"{sum(a == b for a, b in zip(judged, human)) / len(pairs):.0%} пар, ответ «важна или нет» (граница "
             f"{border}) – у {sum((a >= border) == (b >= border) for a, b in zip(judged, human)) / len(pairs):.0%}.\n",
             "| Судья \\ человек | " + " | ".join(map(str, labels.GRADES)) + " |", "|---" * 5 + "|"]
    lines += [f"| {a} | " + " | ".join(str(counts[a, b]) for b in labels.GRADES) + " |" for a in labels.GRADES]
    if (RESULTS / f"{name}-runs.json").exists():
        lines.append("\n" + format_methods_by_human(name, pairs))
    lines.append("\nРасхождения на 2 и больше:\n")
    lines += [f"- {cid}, судья {a}, человек {b}: {titles.get(news_id, news_id)}" for cid, news_id, a, b in pairs
              if abs(a - b) >= 2] or ["нет"]
    lines.append("\nЗаметки человека:\n\n" + format_notes(name, titles))
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"{name}-agreement.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def errors(name: str, examples: int = 3) -> Path:
    """Разбор ошибок для отчета: у каждого метода – сколько новостей с оценкой 0 в первой пятерке и сколько новостей
    с оценкой 3 он не поставил в десятку, с примерами заголовков. Считается по выдаче, которую сохранил `report`."""
    manifest, judged, _ = read_labeled(name)
    titles = {item["id"]: item["title"] for item in manifest["items"]}
    ranked = read_runs(name)["methods"]
    lines = [f"# Разбор ошибок: {name}\n"]
    for method in next(iter(ranked.values())):
        noise, missed = [], []
        for (cid, week), feed in sorted(ranked.items()):
            grades = judged.get((cid, week), {})
            top = feed[method]
            noise += [(cid, news_id) for news_id in top[:5] if grades.get(news_id) == 0]
            missed += [(cid, news_id) for news_id, grade in grades.items() if grade == 3 and news_id not in top[:10]]
        lines.append(f"## {method}\n\nНеважных (0) в первой пятерке: {len(noise)}, критичных (3) вне десятки: "
                     f"{len(missed)}.\n")
        lines += [f"- шум, {cid}: {titles.get(news_id, news_id)}" for cid, news_id in noise[:examples]]
        lines += [f"- пропуск, {cid}: {titles.get(news_id, news_id)}" for cid, news_id in missed[:examples]]
        lines.append("")
    path = RESULTS / f"{name}-errors.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
