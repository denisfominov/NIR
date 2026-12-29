"""Держатся ли выводы без новостей РБК, к которым попал текст чужой статьи.

До 25.12.2026 разбор ленты РБК брал вместо ссылки на новость последнюю ссылку «по теме», и страница скачивалась от
другой статьи. Список таких новостей лежит в `data/labels/wrong-text.json`. До 26.12.2026 вместо статьи РБК бралась
подпись к фотографии, эти новости перечислены в `photo-caption.json`. Те и другие убираются из сохраненных десяток и из
разметки, метрики считаются теми же функциями, что в основных таблицах. Десятки становятся короче: одиннадцатых
новостей в файлах нет. Модель и база новостей не нужны:

    uv run python -m backend.eval.wrong_text        # results/wrong-text.md
"""

import json

from backend.eval import metrics, report, service_check

SAVED = report.LABELS / "wrong-text.json"
CAPTIONS = SAVED.with_name("photo-caption.json")
PAIRS = {"dev": [(report.LLM_METHOD, "M1 BM25"), (report.REFERENCE, "M1 BM25")],
         "test": [(report.LLM_METHOD, "M1 BM25"), (report.LLM_METHOD, report.REFERENCE), (report.REFERENCE, "M1 BM25")]}


def without(feeds: dict, wrong: set[str]) -> dict:
    """То же без новостей `wrong`: у ленты – список новостей каждого метода, у разметки – оценка каждой новости."""
    return {feed: {key: [one for one in value if one not in wrong] if isinstance(value, list) else value
                   for key, value in found.items() if key not in wrong} for feed, found in feeds.items()}


def methods(name: str, wrong: set[str]) -> list[str]:
    judged, runs = report.read_labeled(name)[1], report.read_runs(name)["methods"]
    table = report.evaluate(without(runs, wrong), without(judged, wrong))
    rows = []
    for ours, other in PAIRS[name]:
        mean, low, high, p = report.compare(table, ours)[other]       # разность «другой минус наш»
        values = [report.per_company(table[method]["nDCG@10"], table[method]["feeds"]) for method in (ours, other)]
        rows.append(f"{ours} и {other} | {' | '.join(f'{sum(found) / len(found):.3f}' for found in values)} | "
                    f"{-mean:+.3f} ({-high:+.3f}…{-low:+.3f}) | {report._p(p)}")
    return rows


def service(wrong: set[str]) -> list[str]:
    data = json.loads(service_check.SAVED.read_text(encoding="utf-8"))
    tops, grades = without(data["tops"], wrong), without(data["grades"], wrong)
    order = sorted(cid for cid, known in grades.items() if any(known.values()))
    values = [[metrics.ndcg_at_k(tops[cid][name], grades[cid], 10) for cid in order]
              for name in (service_check.SERVICE, service_check.WORDS)]
    mean, low, high = metrics.paired_bootstrap_difference(*values)
    return [f"лента сервиса и BM25 | {' | '.join(f'{sum(found) / len(found):.3f}' for found in values)} | "
            f"{mean:+.3f} ({low:+.3f}…{high:+.3f}) | {report._p(metrics.paired_permutation_test(*values))}"]


def write() -> str:
    wrong = {name: set(ids) for name, ids in json.loads(SAVED.read_text(encoding="utf-8")).items()}
    captions = json.loads(CAPTIONS.read_text(encoding="utf-8"))
    lines = ["# Без новостей с чужим текстом", "", "| Новости | Что сравнивается | Убрано новостей | nDCG@10 первого | "
             "nDCG@10 второго | разность (95% интервал) | p |", "|---" * 7 + "|"]
    for name, ids in wrong.items():
        for title, removed in (("все", set()), ("без чужих текстов", ids),
                               ("без чужих текстов и подписей", ids | set(captions[name]))):
            for row in service(removed) if name == "service" else methods(name, removed):
                pair, rest = row.split(" | ", 1)
                days = "22–23.12" if name == "service" else name
                lines.append(f"| {days}, {title} | {pair} | {len(removed)} | {rest} |")
    text = "\n".join([*lines, ""])
    (report.RESULTS / "wrong-text.md").write_text(text, encoding="utf-8")
    return text


if __name__ == "__main__":
    print(write())
