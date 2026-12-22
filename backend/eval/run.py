"""Эксперимент одной командой: срез новостей, пул для разметки, таблица результатов.

    uv run python -m backend.eval.run slice --start 2026-12-15 --boundary 2026-12-29 --end 2027-01-12
    uv run python -m backend.eval.run pool --set dev
    uv run python -m backend.eval.run report --set dev

`slice` пишет манифесты `data/slices/dev.json` и `test.json`. `pool` прогоняет все методы по каждой компании и
дописывает объединение их первых `depth` новостей в файлы разметки. `report` считает метрики по размеченным парам и
пишет таблицу в `results/<набор>.md`: среднее по лентам, бутстреп-интервал, p-value парного теста против M3,
покрытие разметкой. Вторая таблица – абляция: M3 без одного признака или без текста статьи, M4 без проверки цитат.

M4 включается, если в `.env` задан `LLM_BACKEND`, M2 – если задан еще и `EMBED_MODEL`. Их ответы кэшируются, поэтому пул
и отчет по одному набору обращаются к модели один раз. Варианты абляции в пул не входят: их новости вне пула
считаются нерелевантными, поэтому для них в таблице есть столбец покрытия.
Часть делится на недели (`slice.weeks`). Для каждой компании и недели строится своя лента на конец недели, все методы
видят одни и те же новости этой недели и не видят новостей из будущего. Единица оценки – лента «компания × неделя».
Ленты, где среди размеченных новостей нет ни одной с оценкой выше 0, в среднее не входят: nDCG у всех методов там 0,
и такие ленты только сближают методы. Их число пишется в отчет.
"""

import argparse
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

from backend.company.load import load_profiles
from backend.config import REPO_ROOT
from backend.eval import baselines, dense, labels, metrics
from backend.eval.slice import load_slice, read_manifest, restore, split_by_time, weeks, write_manifest
from backend.llm.client import OffClient, make_client
from backend.match.links import PROMPT_VERSION, LinkRanker
from backend.match.score import KINDS, Weights, rank
from backend.news.store import connect

SLICES = REPO_ROOT / "data" / "slices"
LABELS = REPO_ROOT / "data" / "labels"
RESULTS = REPO_ROOT / "results"

Method = Callable[..., list[str]]


def by_profile(weights: Weights = Weights()) -> Method:
    def method(company, items, now, k=10):
        return [match.news_id for match in rank(company, items, now, k=k, weights=weights)]
    return method


METHODS: dict[str, Method] = {
    "M0 свежесть": baselines.by_freshness,
    "по названию": baselines.by_name,
    "M1 BM25": baselines.by_bm25,
    "M3 профиль": by_profile(),
}
REFERENCE = "M3 профиль"


def methods(client=None, embedder=None) -> dict[str, Method]:
    """Основные методы. M2 – если задана модель эмбеддингов, M4 – если включена языковая модель."""
    found = dict(METHODS)
    if embedder is not None:
        found["M2 векторы"] = dense.DenseRanker(embedder)
    if client is not None and not isinstance(client, OffClient):
        found["M4 связи LLM"] = LinkRanker(client)
    return found


def headline_only(method: Method) -> Method:
    """Метод, который видит только заголовок и анонс: так проверяется, что дает текст статьи."""
    def variant(company, items, now, k=10):
        return method(company, [{**item, "body": ""} for item in items], now, k=k)
    return variant


def ablation(client=None) -> dict[str, Method]:
    """Варианты для абляции: M3 без одного признака, без свежести, без бонуса заголовка, без текста статьи;
    M4 без проверки цитат."""
    found = {f"M3 без {kind}": by_profile(Weights().without(kind)) for kind in (*KINDS, "freshness", "title")}
    found["M3 без текста статьи"] = headline_only(by_profile())
    if client is not None and not isinstance(client, OffClient):
        found["M4 без проверки цитат"] = LinkRanker(client, check_quotes=False)
    return found


def day(text: str) -> datetime:
    return datetime.fromisoformat(text).replace(tzinfo=timezone.utc)


def make_slices(start: datetime, boundary: datetime, end: datetime, db: Path | None = None) -> dict[str, int]:
    items = load_slice(connect(db), start, end)
    dev, test = split_by_time(items, boundary)
    write_manifest(dev, SLICES / "dev.json", start=start, end=boundary)
    write_manifest(test, SLICES / "test.json", start=boundary, end=end)
    return {"dev": len(dev), "test": len(test)}


def load_set(name: str, db: Path | None = None) -> tuple[list[dict], datetime, datetime]:
    manifest = read_manifest(SLICES / f"{name}.json")
    items, missing = restore(connect(db), manifest)
    if missing:
        print(f"нет в локальной базе: {len(missing)} новостей из {len(manifest['items'])}")
    return items, datetime.fromisoformat(manifest["start"]), datetime.fromisoformat(manifest["end"])


def rankings(items, start, end, methods=METHODS, k=10, companies=None) -> dict[tuple, dict[str, list[str]]]:
    """{(компания, конец недели): {метод: id новостей по порядку}}."""
    companies = companies or load_profiles()
    ranked = {}
    for week_start, week_end in weeks(start, end):
        window = [item for item in items if week_start.isoformat() <= item["published_at"] < week_end.isoformat()]
        for cid, company in companies.items():
            ranked[cid, f"{week_end:%Y-%m-%d}"] = {name: method(company, window, week_end, k=k)
                                                   for name, method in methods.items()}
    return ranked


def pool_set(name: str, depth: int = 10, db: Path | None = None, client=None, embedder=None) -> dict[str, int]:
    items, start, end = load_set(name, db)
    added = {}
    for (cid, week), by_method in rankings(items, start, end, methods(client, embedder), k=depth).items():
        pooled = labels.pool(by_method, depth=depth, seed=f"{name}:{cid}:{week}")
        added[cid] = added.get(cid, 0) + labels.add_to_label_file(LABELS / name / f"{cid}.csv", pooled)
    return added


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


def evaluate(ranked: dict, judged: dict) -> dict[str, dict]:
    """Метрики по методам на лентах, где есть хотя бы одна размеченная новость с оценкой выше 0."""
    feeds = sorted(key for key in ranked if any(judged.get(key, {}).values()))
    table = {}
    for method in next(iter(ranked.values())):
        per_feed = {
            "nDCG@10": [metrics.ndcg_at_k(ranked[key][method], judged[key], 10) for key in feeds],
            "P@10": [metrics.precision_at_k(ranked[key][method], judged[key], 10) for key in feeds],
            "покрытие": [sum(news_id in judged[key] for news_id in ranked[key][method][:10])
                         / max(len(ranked[key][method][:10]), 1) for key in feeds],
        }
        table[method] = {"feeds": feeds, **per_feed}
    return table


def format_table(table: dict[str, dict], reference: str = REFERENCE) -> str:
    lines = ["| Метод | nDCG@10 | 95% интервал | P@10 | покрытие | p против " + reference + " |",
             "|---|---|---|---|---|---|"]
    for method, row in table.items():
        ndcg = row["nDCG@10"]
        low, high = metrics.bootstrap_interval(ndcg) if ndcg else (0.0, 0.0)
        mean = sum(ndcg) / len(ndcg) if ndcg else 0.0
        precision = sum(row["P@10"]) / len(row["P@10"]) if row["P@10"] else 0.0
        coverage = sum(row["покрытие"]) / len(row["покрытие"]) if row["покрытие"] else 0.0
        p_value = "–" if method == reference or not ndcg else \
            f"{metrics.paired_permutation_test(ndcg, table[reference]['nDCG@10']):.3f}"
        lines.append(f"| {method} | {mean:.3f} | {low:.3f}–{high:.3f} | {precision:.3f} | {coverage:.2f} | {p_value} |")
    return "\n".join(lines)


def llm_note(found: dict[str, Method], client) -> str:
    """Модель, версия промпта и доля связей, отброшенных проверкой цитат."""
    rankers = [method for method in found.values() if isinstance(method, LinkRanker) and method.check_quotes]
    if not rankers:
        return "Методы на языковой модели не запускались (LLM_BACKEND=off).\n"
    stats = rankers[0].stats
    proposed = stats["proposed"] or 1
    rejected = sum(count for key, count in stats.items() if key.startswith("rejected_"))
    return (f"Модель: {client.model}, промпт {PROMPT_VERSION}. Модель предложила {stats['proposed']} связей по "
            f"{stats['news']} новостям, проверку не прошли {rejected} ({rejected / proposed:.0%}): цитаты нет в "
            f"тексте – {stats['rejected_quote_not_found']}, в цитате нет названия компании – "
            f"{stats['rejected_name_not_in_quote']}, нет такого факта – {stats['rejected_unknown_fact']}, "
            f"неверный формат – {stats['rejected_format']}. Ошибок сервера модели (новость пропущена): "
            f"{stats['model_errors']}.\n")


def report(name: str, db: Path | None = None, client=None, embedder=None) -> Path:
    items, start, end = load_set(name, db)
    by_company = {path.stem: labels.read_labels(path) for path in sorted((LABELS / name).glob("*.csv"))}
    judged = week_labels(items, start, end, by_company)
    main_methods, variants = methods(client, embedder), ablation(client)
    table = evaluate(rankings(items, start, end, main_methods), judged)
    variant_table = evaluate(rankings(items, start, end, {REFERENCE: main_methods[REFERENCE], **variants}), judged)
    pairs = sum(len(grades) for grades in by_company.values())
    feeds = len(next(iter(table.values()))["feeds"])
    empty = sum(1 for grades in judged.values() if grades and not any(grades.values()))
    week_ends = ", ".join(f"{week_end:%d.%m}" for _, week_end in weeks(start, end))
    text = (f"# Результаты: {name}\n\nНовостей: {len(items)}, размеченных пар: {pairs}. Ленты строятся на конец "
            f"каждой недели ({week_ends}). Лент «компания × неделя» в оценке: {feeds}, исключено лент без "
            f"релевантных новостей: {empty}.\n\n{format_table(table)}\n\n"
            f"## Абляция\n\n{format_table(variant_table)}\n\n{llm_note(main_methods, client)}")
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"{name}.md"
    path.write_text(text, encoding="utf-8")
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    make = commands.add_parser("slice")
    make.add_argument("--start", required=True)
    make.add_argument("--boundary", required=True)
    make.add_argument("--end", required=True)
    for command in ("pool", "report"):
        sub = commands.add_parser(command)
        sub.add_argument("--set", default="dev", choices=["dev", "test"])
    args = parser.parse_args(argv)
    if args.command == "slice":
        print(make_slices(day(args.start), day(args.boundary), day(args.end)))
    elif args.command == "pool":
        added = pool_set(args.set, client=make_client(), embedder=dense.make_embedder())
        print(f"в разметку добавлено {sum(added.values())} пар по {len(added)} компаниям")
    else:
        print(report(args.set, client=make_client(), embedder=dense.make_embedder()).read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
