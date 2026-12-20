"""Эксперимент одной командой: срез новостей, пул для разметки, таблица результатов.

    uv run python -m backend.eval.run slice --start 2026-12-15 --boundary 2026-12-29 --end 2027-01-12
    uv run python -m backend.eval.run pool --set dev
    uv run python -m backend.eval.run report --set dev

`slice` пишет манифесты `data/slices/dev.json` и `test.json`. `pool` прогоняет все методы по каждой компании и
дописывает объединение их первых `depth` новостей в файлы разметки. `report` считает метрики по размеченным парам и
пишет таблицу в `results/<набор>.md`: среднее по компаниям, бутстреп-интервал, p-value парного теста против M3,
покрытие разметкой. Вторая таблица – абляция: M3 без одного признака и M4 без проверки цитат.

Методы на языковой модели (M4) включаются, если в `.env` задан `LLM_BACKEND`. Их ответы кэшируются, поэтому пул
и отчет по одному набору обращаются к модели один раз. Варианты абляции в пул не входят: их новости вне пула
считаются нерелевантными, поэтому для них в таблице есть столбец покрытия.
Лента каждой компании строится на момент конца части: методы видят все новости части, но не новости из будущего.
"""

import argparse
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

from backend.company.load import load_profiles
from backend.config import REPO_ROOT
from backend.eval import baselines, labels, metrics
from backend.eval.slice import load_slice, read_manifest, restore, split_by_time, write_manifest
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


def methods(client=None) -> dict[str, Method]:
    """Основные методы. M4 – если модель включена."""
    found = dict(METHODS)
    if client is not None and not isinstance(client, OffClient):
        found["M4 связи LLM"] = LinkRanker(client)
    return found


def ablation(client=None) -> dict[str, Method]:
    """Варианты для абляции: M3 без одного признака, без свежести, без бонуса заголовка; M4 без проверки цитат."""
    found = {f"M3 без {kind}": by_profile(Weights().without(kind)) for kind in (*KINDS, "freshness", "title")}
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


def load_set(name: str, db: Path | None = None) -> tuple[list[dict], datetime]:
    manifest = read_manifest(SLICES / f"{name}.json")
    items, missing = restore(connect(db), manifest)
    if missing:
        print(f"нет в локальной базе: {len(missing)} новостей из {len(manifest['items'])}")
    return items, datetime.fromisoformat(manifest["end"])


def rankings(items, now, methods=METHODS, k=10, companies=None) -> dict[str, dict[str, list[str]]]:
    """{компания: {метод: id новостей по порядку}}."""
    companies = companies or load_profiles()
    return {cid: {name: method(company, items, now, k=k) for name, method in methods.items()}
            for cid, company in companies.items()}


def pool_set(name: str, depth: int = 10, db: Path | None = None, client=None) -> dict[str, int]:
    items, now = load_set(name, db)
    added = {}
    for cid, by_method in rankings(items, now, methods(client), k=depth).items():
        pooled = labels.pool(by_method, depth=depth, seed=f"{name}:{cid}")
        added[cid] = labels.add_to_label_file(LABELS / name / f"{cid}.csv", pooled)
    return added


def evaluate(ranked: dict[str, dict[str, list[str]]], judged: dict[str, dict[str, int]]) -> dict[str, dict]:
    """Метрики по методам на компаниях, у которых есть разметка."""
    companies = sorted(cid for cid in ranked if judged.get(cid))
    table = {}
    for method in next(iter(ranked.values())):
        per_company = {
            "nDCG@10": [metrics.ndcg_at_k(ranked[cid][method], judged[cid], 10) for cid in companies],
            "P@10": [metrics.precision_at_k(ranked[cid][method], judged[cid], 10) for cid in companies],
            "покрытие": [sum(news_id in judged[cid] for news_id in ranked[cid][method][:10])
                         / max(len(ranked[cid][method][:10]), 1) for cid in companies],
        }
        table[method] = {"companies": companies, **per_company}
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
            f"неверный формат – {stats['rejected_format']}.\n")


def report(name: str, db: Path | None = None, client=None) -> Path:
    items, now = load_set(name, db)
    judged = {path.stem: labels.read_labels(path) for path in sorted((LABELS / name).glob("*.csv"))}
    main_methods, variants = methods(client), ablation(client)
    table = evaluate(rankings(items, now, main_methods), judged)
    variant_table = evaluate(rankings(items, now, {REFERENCE: main_methods[REFERENCE], **variants}), judged)
    pairs = sum(len(grades) for grades in judged.values())
    companies = len(next(iter(table.values()))["companies"])
    text = (f"# Результаты: {name}\n\nНовостей: {len(items)}, компаний с разметкой: {companies}, "
            f"размеченных пар: {pairs}. Момент ленты: {now:%Y-%m-%d %H:%M} UTC.\n\n{format_table(table)}\n\n"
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
        added = pool_set(args.set, client=make_client())
        print(f"в разметку добавлено {sum(added.values())} пар по {len(added)} компаниям")
    else:
        print(report(args.set, client=make_client()).read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
