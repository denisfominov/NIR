"""Эксперимент одной командой: срез новостей, пул для разметки, таблица результатов.

    uv run python -m backend.eval.run slice --start 2026-12-15 --boundary 2026-12-18 --end 2026-12-22
    uv run python -m backend.eval.run pool --set dev
    uv run python -m backend.eval.run judge --set dev
    uv run python -m backend.eval.run agreement --set dev --with check
    uv run python -m backend.eval.run report --set dev
    uv run python -m backend.eval.run train
    uv run python -m backend.eval.run errors --set test
    uv run python -m backend.eval.run repeat --set test
    uv run python -m backend.eval.run agreement --set test

`errors` пишет разбор ошибок в `results/<набор>-errors.md`: неважные новости в первой пятерке и критичные вне
десятки у каждого метода. `repeat` выбирает 10% размеченных пар для повторной разметки вслепую (набор
`<набор>-repeat`), `agreement` считает согласие двух разметок каппой Коэна. `judge` размечает пул моделью-судьей и
готовит выборку для проверки человеком (`backend/eval/judge.py`), `agreement --with check` сравнивает с ней судью.

`train` показывает, как M5 обучается на разметке dev: оценки кросс-валидации и веса признаков. M5 обучается на dev
и участвует только в пуле и отчете test, поэтому пул test строится после разметки dev.
`train --feedback` обучает модель для ленты сервиса на разметке dev и отметках пользователя «полезно» и «не по делу»
(`backend/feedback.py`) и сохраняет ее в `results/m5-service.pkl`. В эксперименте она не участвует.

`slice` пишет манифесты `data/slices/dev.json` и `test.json`. `pool` прогоняет все методы по каждой компании и
дописывает объединение их первых `depth` новостей в файлы разметки. `report` считает метрики по размеченным парам и
пишет таблицу в `results/<набор>.md`: среднее по компаниям, бутстреп-интервал, p-value парного теста против M3,
покрытие разметкой, и время на ленту по записи `pool`. Вторая таблица – абляция: M3 без одного признака или без
текста статьи, M4 без проверки цитат.

M4 включается, если в `.env` задан `LLM_BACKEND`, M2 – если задан еще и `EMBED_MODEL`. Их ответы кэшируются, поэтому пул
и отчет по одному набору обращаются к модели один раз. Варианты абляции в пул не входят: их новости вне пула
считаются нерелевантными, поэтому для них в таблице есть столбец покрытия.
Часть делится на недели (`slice.weeks`). Для каждой компании и недели строится своя лента на конец недели, все методы
видят одни и те же новости этой недели и не видят новостей из будущего. Единица оценки – лента «компания × неделя».
Ленты, где среди размеченных новостей нет ни одной с оценкой выше 0, в среднее не входят: nDCG у всех методов там 0,
и такие ленты только сближают методы. Их число пишется в отчет.
"""

import argparse
import hashlib
import json
import pickle
import random
import time
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from pathlib import Path

from backend.company.load import load_profiles
from backend.config import REPO_ROOT, get_settings
import numpy as np

from backend import feedback
from backend.eval import baselines, dense, judge, labels, learned, metrics
from backend.eval.slice import (changed, collection_gaps, hours_lost, load_slice, read_manifest, restore, weeks,
                               write_manifest)
from backend.llm.client import OffClient, make_client
from backend.match.links import PROMPT_VERSION, LinkRanker
from backend.match.score import KINDS, Weights, rank
from backend.news.sources import SOURCES as FEEDS
from backend.news.store import connect

SLICES = REPO_ROOT / "data" / "slices"
LABELS = REPO_ROOT / "data" / "labels"
RESULTS = REPO_ROOT / "results"

Method = Callable[..., list[str]]
# в пул идут первые 5 новостей каждого метода: с 7 методами пул за неделю – около 500 пар на 24 компании вместо 1000.
# Метрика считается по первой десятке, поэтому у новостей с 6-го по 10-е место оценка есть, только если их поставил
# в пятерку другой метод. Сколько таких оценок есть, показывает столбец покрытия.
POOL_DEPTH = 5


def by_profile(weights: Weights = Weights()) -> Method:
    def method(company, items, now, k=10):
        return [match.news_id for match in rank(company, items, now, k=k, weights=weights)]
    return method


METHODS: dict[str, Method] = {
    "M0 свежесть": baselines.by_freshness,
    "по названию": baselines.by_name,
    "запрос мониторинга": baselines.by_query,
    "M1 BM25": baselines.by_bm25,
    "M3 профиль": by_profile(),
}
REFERENCE = "M3 профиль"


def methods(client=None, embedder=None, model=None) -> dict[str, Method]:
    """Основные методы. M2 – если задана модель эмбеддингов, M4 – если включена языковая модель, M5 – если есть
    модель, обученная на разметке dev."""
    found = dict(METHODS)
    if embedder is not None:
        found["M2 векторы"] = dense.DenseRanker(embedder)
    if model is not None:
        found["M5 обученные веса"] = learned.LearnedRanker(model, embedder)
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
    conn = connect(db)
    # части читаются отдельно: число лент у новости dev не должно учитывать повторы, вышедшие в test
    dev, test = load_slice(conn, start, boundary), load_slice(conn, boundary, end)
    feeds = [feed["id"] for feed in FEEDS]
    for name, part, (a, b) in (("dev", dev, (start, boundary)), ("test", test, (boundary, end))):
        write_manifest(part, SLICES / f"{name}.json", start=a, end=b, gaps=collection_gaps(conn, a, b),
                       hours_lost=hours_lost(conn, a, b, feeds))
    return {"dev": len(dev), "test": len(test)}


def load_set(name: str, db: Path | None = None) -> tuple[list[dict], datetime, datetime]:
    manifest = read_manifest(SLICES / f"{name}.json")
    items, missing = restore(connect(db), manifest)
    if missing:
        print(f"нет в локальной базе: {len(missing)} новостей из {len(manifest['items'])}")
    drift = changed(items, manifest)
    if drift:
        print(f"текст изменился после среза у {len(drift)} новостей из {len(items)}: ответы модели для них не из кэша")
    return items, datetime.fromisoformat(manifest["start"]), datetime.fromisoformat(manifest["end"])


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


def training_data(db: Path | None = None, embedder=None, unpooled: int = 1) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Признаки и ответы (оценка 2–3 или нет) пар dev, группа – компания.

    Размеченные пары – это первые пятерки методов, а ранжировать M5 будет все новости окна. Чтобы модель видела и
    новости, которые не нашел ни один метод, к каждой ленте добавляется столько же случайных новостей вне пула
    (`unpooled` на одну размеченную) с ответом «неважна» – то же допущение, что в оценке.
    """
    items, start, end = load_set("dev", db)
    by_company = {path.stem: labels.read_labels(path) for path in sorted((LABELS / "dev").glob("*.csv"))}
    judged = week_labels(items, start, end, by_company)
    companies = load_profiles()
    X, y, groups = [], [], []
    for week_start, week_end in weeks(start, end):
        window = [item for item in items if week_start.isoformat() <= item["published_at"] < week_end.isoformat()]
        for cid, company in companies.items():
            week = f"{week_end:%Y-%m-%d}"
            grades = judged.get((cid, week), {})
            rows = [i for i, item in enumerate(window) if item["id"] in grades]
            if not rows:
                continue
            outside = [i for i, item in enumerate(window) if item["id"] not in grades and item["id"] not in
                       by_company.get(cid, {})]
            rng = random.Random(f"m5:{cid}:{week}")
            extra = rng.sample(outside, min(len(outside), unpooled * len(rows)))
            # признаки считаются по всему окну, как при ранжировании: BM25 и его нормировка зависят от всех новостей
            X.append(learned.features(company, window, week_end, embedder)[rows + extra])
            y += [grades[window[i]["id"]] >= metrics.RELEVANT_FROM for i in rows] + [False] * len(extra)
            groups += [cid] * (len(rows) + len(extra))
    if not X:
        return np.empty((0, len(learned.FEATURES))), np.array([]), []
    return np.vstack(X), np.asarray(y, dtype=int), groups


def feedback_data(db: Path | None = None, embedder=None) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Отметки пользователя из ленты: «полезно» – важная новость, «не по делу» – нет. Признаки считаются по окну
    ленты, в которой стояла отметка."""
    conn, companies = connect(db), load_profiles()
    X, y, groups = [], [], []
    for row in feedback.all_votes(feedback.connect()):
        company, at = companies.get(row["company_id"]), datetime.fromisoformat(row["at"])
        window = load_slice(conn, at - timedelta(hours=row["hours"]), at)
        rows = [i for i, item in enumerate(window) if item["id"] == row["news_id"]]
        if company is None or not rows:
            continue
        X.append(learned.features(company, window, at, embedder)[rows])
        y.append(row["vote"] > 0)
        groups.append(company.id)
    if not X:
        return np.empty((0, len(learned.FEATURES))), np.array([]), []
    return np.vstack(X), np.asarray(y, dtype=int), groups


def train_service(db: Path | None = None, embedder=None) -> learned.Training:
    """M5 для ленты сервиса: разметка dev и отметки пользователя. В эксперименте эта модель не участвует."""
    X, y, groups = training_data(db, embedder)
    fx, fy, fgroups = feedback_data(db, embedder)
    training = learned.train(np.vstack([X, fx]), np.concatenate([y, fy]).astype(int), groups + fgroups)
    print(f"отметок пользователя: {len(fy)}, из них «полезно»: {int(fy.sum()) if len(fy) else 0}")
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "m5-service.pkl").write_bytes(pickle.dumps({"training": training}))
    return training


def _dev_labels_hash() -> str:
    digest = hashlib.sha256()
    for path in sorted((LABELS / "dev").glob("*.csv")):
        digest.update(path.name.encode() + path.read_bytes())
    return digest.hexdigest()


def train_m5(name: str, db: Path | None = None, embedder=None) -> learned.Training | None:
    """M5 обучается на dev и участвует только в test. Без разметки dev его нет.

    Обученная модель сохраняется в `results/m5.pkl` вместе с хэшем разметки dev, и `pool` и `report` по test берут
    одну и ту же модель. Если разметка dev изменилась после обучения, об этом пишется предупреждение, а модель
    остается прежней: пул test уже построен с ней.
    """
    if name != "test" or not any((LABELS / "dev").glob("*.csv")):
        return None
    path, current = RESULTS / "m5.pkl", _dev_labels_hash()
    if path.exists():
        saved = pickle.loads(path.read_bytes())
        if saved["labels"] != current:
            print("разметка dev изменилась после обучения M5, используется сохраненная модель (удалите "
                  f"{path.name}, чтобы обучить заново)")
        return saved["training"]
    X, y, groups = training_data(db, embedder)
    try:
        training = learned.train(X, y, groups)
    except ValueError as error:
        print(f"M5 не обучен: {error}")
        return None
    RESULTS.mkdir(exist_ok=True)
    path.write_bytes(pickle.dumps({"labels": current, "training": training}))
    return training


def pool_set(name: str, depth: int = POOL_DEPTH, db: Path | None = None, client=None, embedder=None) -> dict[str, int]:
    items, start, end = load_set(name, db)
    training = train_m5(name, db, embedder)
    found = methods(client, embedder, training.model if training else None)
    seconds = {}
    ranked = rankings(items, start, end, found, k=depth, seconds=seconds)
    added = {}
    for (cid, week), by_method in ranked.items():
        pooled = labels.pool(by_method, depth=depth, seed=f"{name}:{cid}:{week}")
        added[cid] = added.get(cid, 0) + labels.add_to_label_file(LABELS / name / f"{cid}.csv", pooled)
    write_cost(name, found, seconds, len(ranked), client)
    return added


def write_cost(name: str, found: dict[str, Method], seconds: dict[str, float], feeds: int, client=None) -> Path:
    """Время на ленту и запросы к модели при построении пула. Пул – первый прогон, поэтому время модели здесь
    честное: ответы еще не в кэше (сколько их было в кэше, тоже записывается)."""
    cost = {method: {"seconds_per_feed": seconds[method] / feeds} for method in found}
    for method, ranker in found.items():
        if isinstance(ranker, LinkRanker):
            cost[method]["requests_per_feed"] = ranker.stats["news"] / feeds
    if client is not None and hasattr(client, "calls"):
        cost["_model"] = {"model": client.model, "requests": client.calls, "from_cache": client.hits,
                          "seconds_per_request": client.seconds / client.calls if client.calls else 0.0}
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"{name}-cost.json"
    path.write_text(json.dumps(cost, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return path


def format_cost(name: str) -> str:
    """Таблица скорости по записи `pool`. Если пул еще не строился, таблицы нет."""
    path = RESULTS / f"{name}-cost.json"
    if not path.exists():
        return ""
    cost = json.loads(path.read_text(encoding="utf-8"))
    model = cost.pop("_model", None)
    lines = ["| Метод | секунд на ленту | запросов к модели на ленту |", "|---|---|---|"]
    for method, row in cost.items():
        requests = f"{row['requests_per_feed']:.1f}" if "requests_per_feed" in row else "–"
        lines.append(f"| {method} | {row['seconds_per_feed']:.3f} | {requests} |")
    note = ""
    if model:
        note = (f"\n\nМодель {model['model']}: {model['requests']} запросов, еще {model['from_cache']} взяты из кэша, "
                f"{model['seconds_per_request']:.1f} с на запрос.")
    return "## Время\n\nИзмерено при построении пула, на этом компьютере.\n\n" + "\n".join(lines) + note + "\n\n"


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
            "nDCG@5": [metrics.ndcg_at_k(ranked[key][method], judged[key], 5) for key in feeds],
            "P@10": [metrics.precision_at_k(ranked[key][method], judged[key], 10) for key in feeds],
            "покрытие": [sum(news_id in judged[key] for news_id in ranked[key][method][:10])
                         / max(len(ranked[key][method][:10]), 1) for key in feeds],
        }
        table[method] = {"feeds": feeds, **per_feed}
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


def format_table(table: dict[str, dict], reference: str = REFERENCE) -> str:
    """Средние по компаниям, бутстреп-интервал, разность с методом сравнения по парному бутстрепу и p-value парного
    перестановочного теста с поправкой Холма на число сравниваемых методов."""
    reference_ndcg = per_company(table[reference]["nDCG@10"], table[reference]["feeds"])
    p_values = {method: metrics.paired_permutation_test(per_company(row["nDCG@10"], row["feeds"]), reference_ndcg)
                for method, row in table.items() if method != reference and row["nDCG@10"]}
    adjusted = metrics.holm(p_values) if p_values else {}
    lines = ["| Метод | nDCG@10 | 95% интервал | nDCG@5 | P@10 | покрытие | разность с " + reference +
             " (95% интервал) | p, Холм |", "|---|---|---|---|---|---|---|---|"]
    for method, row in table.items():
        ndcg = per_company(row["nDCG@10"], row["feeds"])
        low, high = metrics.bootstrap_interval(ndcg) if ndcg else (0.0, 0.0)
        top5 = _mean(per_company(row["nDCG@5"], row["feeds"]))
        precision = _mean(per_company(row["P@10"], row["feeds"]))
        coverage = _mean(per_company(row["покрытие"], row["feeds"]))
        if method in adjusted:
            diff, d_low, d_high = metrics.paired_bootstrap_difference(ndcg, reference_ndcg)
            versus = f"{diff:+.3f} ({d_low:+.3f}…{d_high:+.3f}) | {adjusted[method]:.3f}"
        else:
            versus = "– | –"
        lines.append(f"| {method} | {_mean(ndcg):.3f} | {low:.3f}–{high:.3f} | {top5:.3f} | {precision:.3f} "
                     f"| {coverage:.2f} | {versus} |")
    return "\n".join(lines)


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
        RESULTS.mkdir(exist_ok=True)
        path.write_text(json.dumps({"companies": len(reference_ndcg), "values": found}, ensure_ascii=False, indent=1),
                        encoding="utf-8")
    elif path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        found = saved["values"]
    else:
        return ""
    if not found:
        return ""
    return (f"Наименьшая разность nDCG@10 с {reference}, которую парное сравнение по компаниям заметит с мощностью "
            f"80% (α = 0,05), по разбросу разностей на dev{' до test' if name != 'dev' else ''}: " +
            ", ".join(f"{method} {value:.3f}" for method, value in found.items()) + ".\n\n")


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


KIND_NAMES = {"name": "компания", "term": "продукт или сырье", "topic": "тема", "industry": "отрасль",
              "geo": "география"}
SOURCES = {"both": "M3 и BM25", "m3": "только M3", "bm25": "только BM25"}
REASONS = {"quote_not_found": "цитаты нет в тексте", "quote_word_form": "те же слова в другой форме",
           "quote_short": "цитата короче трех знаков", "name_not_in_quote": "для факта «компания» в цитате нет имени",
           "unknown_fact": "нет такого факта", "format": "неверный формат"}


def llm_note(found: dict[str, Method], client) -> str:
    """Модель, версия промпта и разбор связей M4: причины отказов, виды принятых связей, откуда кандидаты."""
    rankers = [method for method in found.values() if isinstance(method, LinkRanker) and method.check_quotes]
    if not rankers:
        return "Методы на языковой модели не запускались (LLM_BACKEND=off).\n"
    stats = rankers[0].stats
    rejected = sum(count for key, count in stats.items() if key.startswith("rejected_"))
    lines = [f"## Проверка цитат M4\n\nМодель: {client.model}, промпт {PROMPT_VERSION}. Кандидатов {stats['news']}, "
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


def errors(name: str, db: Path | None = None, client=None, embedder=None, examples: int = 3) -> Path:
    """Разбор ошибок для отчета: у каждого метода – сколько новостей с оценкой 0 в первой пятерке и сколько новостей
    с оценкой 3 он не поставил в десятку, с примерами заголовков."""
    items, start, end = load_set(name, db)
    titles = {item["id"]: item["title"] for item in items}
    by_company = {path.stem: labels.read_labels(path) for path in sorted((LABELS / name).glob("*.csv"))}
    judged = week_labels(items, start, end, by_company)
    training = train_m5(name, db, embedder)
    ranked = rankings(items, start, end, methods(client, embedder, training.model if training else None))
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
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"{name}-errors.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def named_counts(items, end: datetime, companies=None) -> dict[str, int]:
    """Сколько новостей набора называют каждую компанию."""
    companies = companies or load_profiles()
    return {cid: len(baselines.by_name(company, items, end, k=len(items))) for cid, company in companies.items()}


def format_gaps(name: str) -> str:
    """Перерывы в сборе из манифеста среза."""
    manifest = read_manifest(SLICES / f"{name}.json")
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


def report(name: str, db: Path | None = None, client=None, embedder=None) -> Path:
    items, start, end = load_set(name, db)
    by_company = {path.stem: labels.read_labels(path) for path in sorted((LABELS / name).glob("*.csv"))}
    judged = week_labels(items, start, end, by_company)
    training = train_m5(name, db, embedder)
    main_methods, variants = methods(client, embedder, training.model if training else None), ablation(client)
    table = evaluate(rankings(items, start, end, main_methods), judged)
    variant_table = evaluate(rankings(items, start, end, {REFERENCE: main_methods[REFERENCE], **variants}), judged)
    pairs = sum(len(grades) for grades in by_company.values())
    feeds = len(next(iter(table.values()))["feeds"])
    empty = sum(1 for grades in judged.values() if grades and not any(grades.values()))
    week_ends = ", ".join(f"{week_end:%d.%m}" for _, week_end in weeks(start, end))
    text = (f"# Результаты: {name}\n\nНовостей: {len(items)}, размеченных пар: {pairs}. Ленты строятся на конец "
            f"каждой недели ({week_ends}). Лент «компания × неделя» в оценке: {feeds}, исключено лент без "
            f"релевантных новостей: {empty}. {format_gaps(name)}\n\n{format_table(table)}\n\n"
            f"{detectable(name, table)}"
            f"## Абляция\n\n{format_table(variant_table)}\n\n"
            f"## Компании, которых называют часто и редко\n\n{format_groups(table, named_counts(items, end))}\n\n"
            f"{format_cost(name)}{llm_note(main_methods, client)}")
    if training:
        text += f"\n## M5: обучение на dev\n\n{learned.format_training(training)}"
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"{name}.md"
    path.write_text(text, encoding="utf-8")
    return path


def judge_labels(name: str, db: Path | None = None, client=None) -> dict[str, int]:
    """Разметка пула моделью-судьей, выборка для проверки человеком – в `<набор>-check/`."""
    from backend.eval.label_app import _week
    client = client or make_client(model=get_settings().judge_model)
    found = judge.judge_set(LABELS / name, client, connect(db), week=lambda published: _week(name, published))
    found["check"] = judge.make_check(LABELS / name)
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
    commands.add_parser("train").add_argument("--feedback", action="store_true",
                                              help="модель для ленты сервиса: разметка dev и отметки пользователя")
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
        print(errors(args.set, client=make_client(), embedder=dense.make_embedder()).read_text(encoding="utf-8"))
    elif args.command == "repeat":
        print(f"для повторной разметки выбрано {labels.make_repeat(LABELS / args.set)} пар, набор {args.set}-repeat")
    elif args.command == "agreement":
        found = labels.agreement(LABELS / args.set, args.other)
        print(f"пар: {found['pairs']}, каппа с квадратичными весами: {found['kappa_quadratic']:.3f}, "
              f"простая каппа: {found['kappa']:.3f}, совпадений: {found['same']:.0%}")
    elif args.command == "judge":
        print(judge_labels(args.set))
    elif args.command == "train" and args.feedback:
        print(learned.format_training(train_service(embedder=dense.make_embedder())))
    elif args.command == "train":
        training = train_m5("test", embedder=dense.make_embedder())
        print(learned.format_training(training) if training else "нет разметки dev для обучения M5")
    elif args.command == "pool":
        added = pool_set(args.set, client=make_client(), embedder=dense.make_embedder())
        print(f"в разметку добавлено {sum(added.values())} пар по {len(added)} компаниям")
    else:
        print(report(args.set, client=make_client(), embedder=dense.make_embedder()).read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
