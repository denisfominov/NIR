"""Эксперимент по шагам: срез новостей, пул для разметки, разметка судьей, прогон методов и отчет.

    uv run python -m backend.eval.run slice --start 2026-12-15 --boundary 2026-12-18 --end 2026-12-22
    uv run python -m backend.eval.run pool --set dev
    uv run python -m backend.eval.run judge --set dev
    uv run python -m backend.eval.run agreement --set dev --with check
    uv run python -m backend.eval.run report --set dev
    uv run python -m backend.eval.run train

- `slice` пишет манифесты `data/slices/dev.json` и `test.json`.
- `pool` прогоняет методы по каждой компании и дописывает объединение их первых `POOL_DEPTH` новостей в файлы разметки.
- `judge` размечает пул моделью-судьей и готовит выборку для проверки человеком (`backend/eval/judge.py`),
  `agreement --with check` сравнивает судью с человеком каппой Коэна. `repeat` выбирает 10% размеченных пар для
  повторной разметки вслепую (набор `<набор>-repeat`), `agreement` без `--with` сравнивает две разметки.
- `train` обучает M5 на разметке dev (`backend/eval/m5.py`). M5 участвует только в пуле и отчете test, поэтому пул
  test строится после разметки dev.
- `report` прогоняет методы и варианты абляции, сохраняет их выдачу в `results/<набор>-runs.json` и пишет таблицы
  `results/<набор>.md` (`backend/eval/report.py`). С `--from-runs` методы не запускаются: таблицы пересчитываются по
  файлам репозитория. `errors` пишет по той же выдаче разбор ошибок `results/<набор>-errors.md`.

M4 и прямой выбор модели включаются, если в `.env` задан `LLM_BACKEND`, M2 – если задан еще и `EMBED_MODEL`. Ответы
моделей кэшируются, поэтому пул и отчет по одному набору обращаются к модели один раз.

Часть среза делится на недели (`slice.weeks`). Для каждой компании и недели строится своя лента на конец недели, все
методы видят одни и те же новости этой недели и не видят новостей из будущего. Единица оценки – лента «компания ×
неделя».
"""

import argparse
import json
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

from backend.company.load import load_profiles
from backend.config import get_settings
from backend.eval import baselines, judge, labels, m5, report
from backend.eval.slice import collection_gaps, hours_lost, load_set, read_manifest, week_label, weeks, write_manifest
from backend.llm.client import OffClient, make_client
from backend.match import dense, learned
from backend.match.bm25 import by_bm25
from backend.match.links import PROMPT_VERSION, SERVICE_DEPTH, LinkRanker
from backend.match.score import Weights, rank
from backend.news.sources import SOURCES as FEEDS
from backend.news.store import connect
from backend.news.window import load_window

Method = Callable[..., list[str]]
# в пул идут первые 10 новостей каждого метода и каждого варианта абляции: метрики считаются по первой десятке, и в
# ней у каждой строки таблицы оценены все новости. На 24 компании это около 1200 пар, их размечает модель-судья.
POOL_DEPTH = 10


def by_profile(weights: Weights = Weights(), narrow: bool = True) -> Method:
    def method(company, items, now, k=10):
        return [match.news_id for match in rank(company, items, now, k=k, weights=weights, narrow=narrow)]
    return method


METHODS: dict[str, Method] = {
    "M0 свежесть": baselines.by_freshness,
    "по названию": baselines.by_name,
    "запрос мониторинга": baselines.by_query,
    "M1 BM25": by_bm25,
    report.REFERENCE: by_profile(),
}


def methods(client=None, embedder=None, model=None) -> dict[str, Method]:
    """Основные методы. M2 – если задана модель эмбеддингов, M4 и прямой выбор – если включена языковая модель, M5 –
    если есть модель, обученная на разметке dev."""
    found = dict(METHODS)
    if embedder is not None:
        found["M2 векторы"] = dense.DenseRanker(embedder)
    if model is not None:
        found["M5 обученные веса"] = learned.LearnedRanker(model, embedder)
    if client is not None and not isinstance(client, OffClient):
        found["прямой выбор LLM"] = baselines.DirectChoice(client)
        found[report.LLM_METHOD] = LinkRanker(client)
    return found


# части M3, которые выключает абляция, и как они называются в отчете
PARTS = {"name": "названия компании", "term": "фраз профиля", "topic": "тем", "industry": "отрасли",
         "geo": "географии", "title": "бонуса заголовка", "freshness": "свежести", "doubt": "сомнений"}


def headline_only(method: Method) -> Method:
    """Метод, который видит только заголовок и анонс: так проверяется, что дает текст статьи."""
    def variant(company, items, now, k=10):
        return method(company, [{**item, "body": ""} for item in items], now, k=k)
    return variant


def ablation(client=None) -> dict[str, Method]:
    """Варианты для абляции: M3 без одной части, с широкой отраслью и без текста статьи; M4 без проверки цитат, без
    сомнений и с глубиной кандидатов, как в сервисе."""
    found = {f"M3 без {part}": by_profile(Weights().without(kind)) for kind, part in PARTS.items()}
    found["M3 с отраслью вместо подотрасли"] = by_profile(narrow=False)
    found["M3 без текста статьи"] = headline_only(by_profile())
    if client is not None and not isinstance(client, OffClient):
        found["M4 без проверки цитат"] = LinkRanker(client, check_quotes=False)
        found["M4 без сомнений"] = LinkRanker(client, Weights().without("doubt"))
        found[f"M4 с глубиной {SERVICE_DEPTH}"] = LinkRanker(client, depth=SERVICE_DEPTH)
    return found


def day(text: str) -> datetime:
    return datetime.fromisoformat(text).replace(tzinfo=timezone.utc)


def make_slices(start: datetime, boundary: datetime, end: datetime, db: Path | None = None) -> dict[str, int]:
    """Манифесты dev и test. Размеченная часть не перезаписывается: сборщик склеивает повторы заново по окну в 7 дней,
    и новый срез того же периода немного отличается от того, к которому относится разметка."""
    conn = connect(db)
    # части читаются отдельно: число лент у новости dev не должно учитывать повторы, вышедшие в test
    dev, test = load_window(conn, start, boundary), load_window(conn, boundary, end)
    feeds, sizes = [feed["id"] for feed in FEEDS], {}
    for name, part, (a, b) in (("dev", dev, (start, boundary)), ("test", test, (boundary, end))):
        path = report.SLICES / f"{name}.json"
        if path.exists() and any((report.LABELS / name).glob("*.csv")):
            sizes[name] = read_manifest(path)["count"]
            print(f"срез {name} уже размечен, манифест не меняется")
            continue
        write_manifest(part, path, start=a, end=b, gaps=collection_gaps(conn, a, b),
                       hours_lost=hours_lost(conn, a, b, feeds))
        sizes[name] = len(part)
    return sizes


def rankings(items, start, end, methods=METHODS, k=10, companies=None,
             seconds: dict[str, float] | None = None) -> dict[tuple, dict[str, list[str]]]:
    """{(компания, конец недели): {метод: id новостей по порядку}}. В `seconds` складывается время каждого метода."""
    companies = companies or load_profiles()
    seconds = {} if seconds is None else seconds
    ranked = {}
    for week_start, week_end in weeks(start, end):
        window = [item for item in items if week_start.isoformat() <= item["published_at"] < week_end.isoformat()]
        for cid, company in companies.items():
            feed = {}
            for name, method in methods.items():
                started = time.perf_counter()
                feed[name] = method(company, window, week_end, k=k)
                seconds[name] = seconds.get(name, 0.0) + time.perf_counter() - started
            ranked[cid, f"{week_end:%Y-%m-%d}"] = feed
    return ranked


def pool_set(name: str, depth: int = POOL_DEPTH, db: Path | None = None, client=None, embedder=None) -> dict[str, int]:
    items, start, end = load_set(report.SLICES / f"{name}.json", db)
    training = m5.trained(db, embedder) if name == "test" else None
    found = methods(client, embedder, training.model if training else None)
    seconds = {}
    ranked = rankings(items, start, end, found, k=depth, seconds=seconds)
    write_cost(name, found, seconds, len(ranked), client)
    variants = rankings(items, start, end, ablation(client), k=depth)
    added = {}
    for (cid, week), by_method in ranked.items():
        pooled = labels.pool({**by_method, **variants[cid, week]}, depth=depth, seed=f"{name}:{cid}:{week}")
        added[cid] = added.get(cid, 0) + labels.add_to_label_file(report.LABELS / name / f"{cid}.csv", pooled)
    return added


def write_cost(name: str, found: dict[str, Method], seconds: dict[str, float], feeds: int, client=None) -> Path:
    """Время на ленту и запросы к модели при построении пула. Первый прогон спрашивает модель, повторный берет ответы
    из кэша, и его время ничего не говорит о скорости. Поэтому запись остается от прогона, где запросов было больше."""
    path = report.RESULTS / f"{name}-cost.json"
    if path.exists():
        before = json.loads(path.read_text(encoding="utf-8")).get("_model", {}).get("requests", 0)
        if before > getattr(client, "calls", 0):
            return path
    cost = {method: {"seconds_per_feed": seconds[method] / feeds} for method in found}
    for method, ranker in found.items():
        if isinstance(ranker, LinkRanker):
            cost[method]["requests_per_feed"] = ranker.stats["news"] / feeds
        elif isinstance(ranker, baselines.DirectChoice):
            cost[method]["requests_per_feed"] = 1
    if client is not None and hasattr(client, "calls"):
        cost["_model"] = {"model": client.model, "requests": client.calls, "from_cache": client.hits,
                          "seconds_per_request": client.seconds / client.calls if client.calls else 0.0}
    report.RESULTS.mkdir(exist_ok=True)
    path.write_text(json.dumps(cost, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return path


def named(items, end: datetime, companies=None) -> dict[str, list[str]]:
    """Новости набора, в которых названа каждая компания."""
    companies = companies or load_profiles()
    return {cid: baselines.by_name(company, items, end, k=len(items)) for cid, company in companies.items()}


def save_runs(name: str, db: Path | None = None, client=None, embedder=None) -> Path:
    """Прогон всех методов на наборе. Сохраняется все, что нужно таблицам, кроме разметки: первые 10 новостей каждой
    ленты у каждого метода, новости с названием компании, счетчики связей M4 и описание обучения M5."""
    items, start, end = load_set(report.SLICES / f"{name}.json", db)
    training = m5.trained(db, embedder) if name == "test" else None
    main_methods = methods(client, embedder, training.model if training else None)
    parts = {"methods": rankings(items, start, end, main_methods),
             "ablation": rankings(items, start, end, ablation(client))}
    runs = {part: {"/".join(feed): {method: " ".join(ids) for method, ids in by_method.items()}
                   for feed, by_method in ranked.items()} for part, ranked in parts.items()}
    runs["named"] = {cid: " ".join(ids) for cid, ids in named(items, end).items()}
    ranker = main_methods.get(report.LLM_METHOD)
    runs["m4"] = {"model": client.model, "prompt": PROMPT_VERSION, "stats": ranker.stats} if ranker else {}
    runs["m5"] = learned.format_training(training) if training else ""
    report.RESULTS.mkdir(exist_ok=True)
    path = report.RESULTS / f"{name}-runs.json"
    path.write_text(json.dumps(runs, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return path


def judge_labels(name: str, db: Path | None = None, client=None) -> dict[str, int]:
    """Разметка пула моделью-судьей, выборка для проверки человеком – в `<набор>-check/`."""
    client = client or make_client(model=get_settings().judge_model)
    manifest = report.SLICES / f"{name}.json"
    found = judge.judge_set(report.LABELS / name, client, connect(db), week=lambda moment: week_label(manifest, moment))
    found["check"] = judge.make_check(report.LABELS / name)
    return found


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
    commands.choices["report"].add_argument("--from-runs", action="store_true",
                                            help="пересчитать таблицы по сохраненной выдаче, без базы и моделей")
    commands.add_parser("train")
    sub = commands.add_parser("errors")
    sub.add_argument("--set", default="test", choices=["dev", "test"])
    for command in ("repeat", "agreement"):
        sub = commands.add_parser(command)
        sub.add_argument("--set", default="test", choices=["dev", "test"])
    commands.choices["agreement"].add_argument("--with", dest="other", default="repeat", choices=["repeat", "check"])
    commands.add_parser("judge").add_argument("--set", default="dev", choices=["dev", "test"])
    args = parser.parse_args(argv)
    if args.command == "slice":
        print(make_slices(day(args.start), day(args.boundary), day(args.end)))
    elif args.command == "errors":
        print(report.errors(args.set).read_text(encoding="utf-8"))
    elif args.command == "repeat":
        count = labels.make_repeat(report.LABELS / args.set)
        print(f"для повторной разметки выбрано {count} пар, набор {args.set}-repeat")
    elif args.command == "agreement":
        found = labels.agreement(report.LABELS / args.set, args.other)
        print(f"пар: {found['pairs']}, каппа с квадратичными весами: {found['kappa_quadratic']:.3f}, "
              f"простая каппа: {found['kappa']:.3f}, совпадений: {found['same']:.0%}")
    elif args.command == "judge":
        print(judge_labels(args.set))
    elif args.command == "train":
        training = m5.trained(embedder=dense.make_embedder())
        print(learned.format_training(training) if training else "нет разметки dev для обучения M5")
    elif args.command == "pool":
        added = pool_set(args.set, client=make_client(), embedder=dense.make_embedder())
        print(f"в разметку добавлено {sum(added.values())} пар по {len(added)} компаниям")
    else:
        if not args.from_runs:
            save_runs(args.set, client=make_client(), embedder=dense.make_embedder())
        print(report.write(args.set).read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
