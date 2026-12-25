"""Время формирования ленты от числа компаний и новостей. Пишет `results/scaling.json` и `results/scaling.md`.

    uv run python -m backend.eval.scaling               # M3, BM25 и склейка повторов, несколько минут
    uv run python -m backend.eval.scaling --model 3     # еще и M4 без кэша ответов, три повтора, около двух часов

Две серии. В первой новости одни и те же, меняется число компаний. Во второй компания одна, меняется число новостей.
Меньшая выборка новостей всегда входит в большую. «Первый расчет» – кэши разбора очищены: слова новостей приводятся к
начальной форме. «Повторный» – новости уже разобраны, как в сервисе после первого открытия ленты.

Перед замером один вызов делается вхолостую, быстрые вызовы измеряются пакетами не короче `BATCH` секунд. Порядок роста
проверяется показателем степени a в зависимости «время ~ n^a»: это наклон прямой в логарифмических осях, 1 – линейный
рост, 2 – квадратичный. Склейка повторов разделена на построение векторов и сравнение пар: до нескольких тысяч записей
первое дольше, и квадратичный рост второго в общем времени не виден.

M4 спрашивает модель о каждом кандидате, поэтому рядом со временем записано число запросов. Модель одна на компьютер:
если во время замера сборщик переводил новости, замер отбрасывается и повторяется.
"""

import argparse
import json
import math
import platform
import random
import sqlite3
import statistics
import time
import tracemalloc
from datetime import datetime, timezone
from pathlib import Path

from backend.company.load import load_profiles
from backend.config import get_settings
from backend.eval import report
from backend.eval.slice import load_set
from backend.llm.client import make_client
from backend.match import bm25, score, tags, text
from backend.match.links import DEPTH, SERVICE_DEPTH, LinkRanker
from backend.news.dedup import THRESHOLD, group_duplicates, similar_pairs, vectors
from backend.news.store import connect

NEWS, COMPANIES = (10, 20, 50, 100, 500, 1000, 3000), (1, 2, 4, 8, 16, 24)
MODEL_NEWS, MODEL_COMPANIES = (10, 20, 50, 100, 500, 3000), (1, 2, 4)
RECORDS = (1000, 2000, 4000, 8000, 16000)      # записи лент до склейки, за неделю их 10–12 тысяч
FIRST = "magnit"
REPEATS, RECORD_REPEATS = 7, 3
BATCH, MAX_CALLS = 0.01, 128
FIT_FROM = 100                                 # на меньшем числе новостей время определяют накладные расходы
TRIES = 5


def forget() -> None:
    """Очищает все, что запоминается при разборе новостей. Словарь pymorphy3 остается загруженным."""
    for cached in (text.lemma, text.lemmas, tags.text_factors, bm25.is_content, bm25.index_of):
        cached.cache_clear()


def seconds(call, prepare=None, repeats: int = REPEATS) -> list[float]:
    """Секунды одного вызова в каждом повторе. С `prepare` вызов в пакете один: подготовка нужна перед каждым."""
    def batch(calls: int) -> float:
        if prepare:
            prepare()
        started = time.perf_counter()
        for _ in range(calls):
            call()
        return time.perf_counter() - started
    calls, spent = 1, batch(1)
    while not prepare and spent < BATCH and calls < MAX_CALLS:
        calls *= 2
        spent = batch(calls)
    return [batch(calls) / calls for _ in range(repeats)]


def exponent(row: dict, start: float = 0) -> float:
    """Показатель степени a в «время ~ n^a» по медианам, метод наименьших квадратов в логарифмических осях."""
    points = [(math.log(int(n)), math.log(statistics.median(spent))) for n, spent in row.items() if int(n) >= start]
    return statistics.linear_regression(*zip(*points)).slope


def records(db: Path | None) -> list[dict]:
    """Записи лент до склейки в случайном порядке."""
    conn = sqlite3.connect(f"file:{db or get_settings().news_db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    found = [dict(row) for row in conn.execute("SELECT * FROM news_items ORDER BY id")]
    return random.Random(0).sample(found, len(found))


def duplicates(found: list[dict]) -> tuple[dict[str, dict[int, list[float]]], int]:
    """Время склейки по шагам и наибольшая память на самом большом числе записей, МБ."""
    sizes = [n for n in RECORDS if n <= len(found)]
    ready = {n: vectors(found[:n]) for n in sizes}

    def row(call):
        return {n: seconds(lambda n=n: call(n), repeats=RECORD_REPEATS) for n in sizes}
    spent = {"склейка повторов, всего": row(lambda n: group_duplicates(found[:n])),
             "склейка повторов, векторы": row(lambda n: vectors(found[:n])),
             "склейка повторов, сравнение пар": row(lambda n: similar_pairs(found[:n], ready[n], THRESHOLD))}
    tracemalloc.start()
    group_duplicates(found[:sizes[-1]])
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return spent, round(peak / 1e6)


def vocabulary_growth(items: list) -> dict[int, tuple[int, int]]:
    """Слов в новостях и разных слов: морфология разбирает каждое разное слово один раз."""
    found = {}
    for n in NEWS:
        every = [word for item in items[:n] for word in text.words(tags.news_text(item))]
        found[n] = (len(every), len(set(every)))
    return found


def fast(companies: list, items: list, end) -> dict[str, dict[int, list[float]]]:
    """Методы без языковой модели."""
    def feeds(count, news):
        return lambda: [score.rank(company, news, end) for company in companies[:count]]
    feeds(len(companies), items)()                       # фразы профилей и словаря разобраны до замера
    rows = {"M3 от числа компаний, первый расчет": {n: seconds(feeds(n, items), forget) for n in COMPANIES}}
    feeds(1, items)()
    rows["M3 от числа компаний, повторный"] = {n: seconds(feeds(n, items)) for n in COMPANIES}
    rows["M3 от числа новостей, первый расчет"] = {n: seconds(feeds(1, items[:n]), forget) for n in NEWS}
    feeds(1, items)()
    rows["M3 от числа новостей, повторный"] = {n: seconds(feeds(1, items[:n])) for n in NEWS}
    rows["BM25 от числа новостей, первый расчет"] = {
        n: seconds(lambda n=n: bm25.by_bm25(companies[0], items[:n], end), forget) for n in NEWS}
    return rows


def translated(start: datetime) -> int:
    """Сколько новостей сборщик перевел той же моделью с момента `start`."""
    query = "SELECT COUNT(*) FROM translations WHERE created_at >= ?"
    return connect().execute(query, (start.isoformat(),)).fetchone()[0]


def ask(ranker: LinkRanker, company, items: list, end) -> dict:
    """Одна лента M4 без кэша ответов: число запросов и время. Замер, которому мешал перевод, повторяется."""
    for _ in range(TRIES):
        started, before = datetime.now(timezone.utc), ranker.stats["news"]
        clock = time.perf_counter()
        ranker.rank(company, items, end)
        spent = time.perf_counter() - clock
        if not translated(started):
            return {"requests": ranker.stats["news"] - before, "seconds": round(spent, 1)}
    raise SystemExit("перевод новостей мешает каждому замеру, запустите позже")


def model(companies: list, items: list, end, repeats: int, save) -> None:
    client = make_client().client                        # без обертки с кэшем ответов
    service, deep = LinkRanker(client, depth=SERVICE_DEPTH, refined=True), LinkRanker(client)
    service.ask(companies[-1], items[0])                 # модель загружена в память до первого замера
    news, feeds, full = {n: [] for n in MODEL_NEWS}, {}, []
    for _ in range(repeats):
        for n in MODEL_NEWS:
            news[n].append(ask(service, companies[0], items[:n], end))
            save({"news": news, "companies": feeds, "deep": full})
        for company in companies[:max(MODEL_COMPANIES)]:
            feeds.setdefault(company.id, []).append(ask(service, company, items, end))
            save({"news": news, "companies": feeds, "deep": full})
        full.append(ask(deep, companies[0], items, end))
        save({"news": news, "companies": feeds, "deep": full})


def middle(values) -> str:
    digits = 0 if min(values) > 10 else 4                # доли секунды важны только быстрым этапам
    return f"{statistics.median(values):.{digits}f} ({min(values):.{digits}f}–{max(values):.{digits}f})"


def format_all(found: dict) -> str:
    lines = [f"# Время от числа компаний и новостей\n\n{found['computer']}, новости dev, повторов {REPEATS}, у склейки "
             f"{RECORD_REPEATS}. Медиана, в скобках наименьшее и наибольшее, секунды. Показатель степени a: "
             "время ~ n^a."]
    for name, row in found["fast"].items():
        start = FIT_FROM if "новостей" in name else 0
        lines += [f"\n{name}, a = {exponent(row, start):.2f}{f' (от {start})' if start else ''}\n",
                  "| Сколько | время, с |", "|---|---|"]
        lines += [f"| {n} | {middle(spent)} |" for n, spent in row.items()]
    if grown := found.get("words"):
        lines += ["\nСлов в новостях\n", "| Новостей | всего слов | разных слов |", "|---|---|---|"]
        lines += [f"| {n} | {every} | {different} |" for n, (every, different) in grown.items()]
    if peak := found.get("memory"):
        lines.append(f"\nСклейка {peak['records']} записей занимает не больше {peak['megabytes']} МБ.")
    if asked := found.get("model"):
        lines += [f"\nM4 без кэша ответов, {asked['name']}, глубина {SERVICE_DEPTH}, одна компания\n",
                  "| Новостей | запросов | время, с |", "|---|---|---|"]
        lines += [f"| {n} | {runs[0]['requests']} | {middle([run['seconds'] for run in runs])} |"
                  for n, runs in asked["news"].items() if runs]
        lines += ["\nM4 по компаниям, все новости\n", "| Компания | запросов | время, с |", "|---|---|---|"]
        lines += [f"| {cid} | {runs[0]['requests']} | {middle([run['seconds'] for run in runs])} |"
                  for cid, runs in asked["companies"].items()]
        if asked["deep"]:
            lines.append(f"\nГлубина {DEPTH}, одна компания, все новости: запросов {asked['deep'][0]['requests']}, "
                         f"{middle([run['seconds'] for run in asked['deep']])} с.")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", type=int, default=0, help="повторов M4 без кэша, 0 – не замерять")
    parser.add_argument("--db", type=Path, help="база с новостями dev, если они лежат не в основной базе")
    asked = parser.parse_args()
    path = report.RESULTS / "scaling.json"
    found: dict = {}
    items, _, end = load_set(report.SLICES / "dev.json", asked.db)
    items = random.Random(0).sample(items, len(items))
    companies = sorted(load_profiles().values(), key=lambda company: (company.id != FIRST, company.id))

    def save(**part) -> None:
        nonlocal found
        found = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        found.update(part, computer=f"{platform.system()} {platform.machine()}")
        path.write_text(json.dumps(found, ensure_ascii=False, indent=1), encoding="utf-8")
        path.with_suffix(".md").write_text(format_all(json.loads(json.dumps(found))), encoding="utf-8")

    if asked.model:
        name = make_client().model
        model(companies, items, end, asked.model, lambda part: save(model={"name": name, **part}))
    else:
        every = records(asked.db)
        steps, peak = duplicates(every)
        save(fast=fast(companies, items, end) | steps, words=vocabulary_growth(items),
             memory={"records": max(n for n in RECORDS if n <= len(every)), "megabytes": peak})
    print(path.with_suffix(".md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
