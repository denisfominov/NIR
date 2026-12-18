"""Эксперимент одной командой: срез новостей, пул для разметки, таблица результатов.

    uv run python -m backend.eval.run slice --start 2026-12-15 --boundary 2026-12-29 --end 2027-01-12
    uv run python -m backend.eval.run pool --set dev
    uv run python -m backend.eval.run report --set dev

`slice` пишет манифесты `data/slices/dev.json` и `test.json`. `pool` прогоняет все методы по каждой компании и
дописывает объединение их первых `depth` новостей в файлы разметки. `report` считает метрики по размеченным парам и
пишет таблицу в `results/<набор>.md`: среднее по компаниям, бутстреп-интервал, p-value парного теста против M3.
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
from backend.match.score import Weights, rank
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


def pool_set(name: str, depth: int = 10, db: Path | None = None) -> dict[str, int]:
    items, now = load_set(name, db)
    added = {}
    for cid, by_method in rankings(items, now, k=depth).items():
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
        }
        table[method] = {"companies": companies, **per_company}
    return table


def format_table(table: dict[str, dict], reference: str = REFERENCE) -> str:
    lines = ["| Метод | nDCG@10 | 95% интервал | P@10 | p против " + reference + " |", "|---|---|---|---|---|"]
    for method, row in table.items():
        ndcg = row["nDCG@10"]
        low, high = metrics.bootstrap_interval(ndcg) if ndcg else (0.0, 0.0)
        mean = sum(ndcg) / len(ndcg) if ndcg else 0.0
        precision = sum(row["P@10"]) / len(row["P@10"]) if row["P@10"] else 0.0
        p_value = "–" if method == reference or not ndcg else \
            f"{metrics.paired_permutation_test(ndcg, table[reference]['nDCG@10']):.3f}"
        lines.append(f"| {method} | {mean:.3f} | {low:.3f}–{high:.3f} | {precision:.3f} | {p_value} |")
    return "\n".join(lines)


def report(name: str, db: Path | None = None) -> Path:
    items, now = load_set(name, db)
    judged = {path.stem: labels.read_labels(path) for path in sorted((LABELS / name).glob("*.csv"))}
    table = evaluate(rankings(items, now), judged)
    pairs = sum(len(grades) for grades in judged.values())
    companies = len(next(iter(table.values()))["companies"])
    text = (f"# Результаты: {name}\n\nНовостей: {len(items)}, компаний с разметкой: {companies}, "
            f"размеченных пар: {pairs}. Момент ленты: {now:%Y-%m-%d %H:%M} UTC.\n\n{format_table(table)}\n")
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
        added = pool_set(args.set)
        print(f"в разметку добавлено {sum(added.values())} пар по {len(added)} компаниям")
    else:
        print(report(args.set).read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
