"""Скорость сервиса и методов на новостях dev. Пишет `results/speed.md`, числа зависят от компьютера.

    uv run python -m backend.eval.speed --requests 12

`--requests` – сколько раз спросить языковую модель (0 – не спрашивать). Готовые ответы из кэша при замере не берутся.
"""

import argparse
import platform
import random
import statistics
import time
from datetime import timedelta

from backend.company.load import load_profiles
from backend.eval import m5, report, run
from backend.eval.baselines import DirectChoice
from backend.eval.slice import load_set
from backend.llm.client import OffClient, make_client
from backend.match import dense
from backend.match.links import DEPTH, SERVICE_DEPTH, LinkRanker
from backend.news.store import connect
from backend.news.window import load_window
from backend.service import feed

QUERY = "ключевая ставка"
WINDOWS = {24: "сутки", 72: "3 дня", 168: "неделю"}


def timed(call, *args) -> float:
    started = time.perf_counter()
    call(*args)
    return time.perf_counter() - started


def table(title: str, rows: dict[str, list[float]]) -> str:
    lines = [f"| {name} | {statistics.median(seconds):.2f} | {max(seconds):.2f} |" for name, seconds in rows.items()]
    return "\n".join([f"| {title} | медиана, с | худшее, с |", "|---|---|---|", *lines])


def service(companies: list, end) -> dict[str, list[float]]:
    """Время ответа ленты по профилю и поиска. Первый запрос дольше: слова новостей приводятся к начальной форме."""
    rows = {"первая лента после запуска, 3 дня": [timed(feed.build, companies[0], "profile", end, 72)]}
    for hours, name in WINDOWS.items():
        count = len(load_window(connect(), end - timedelta(hours=hours), end))
        feed.build(companies[0], "profile", end, hours)       # новости этого окна разобраны, дальше обычные запросы
        rows[f"лента за {name}, новостей {count}"] = [timed(feed.build, company, "profile", end, hours)
                                                      for company in companies]
    rows[f"поиск «{QUERY}» за 3 дня"] = [timed(feed.build, company, "profile", end, 72, QUERY)
                                         for company in companies]
    return rows


def model(client, companies: list, items: list, end, requests: int) -> tuple[dict[str, list[float]], str]:
    """Время одного запроса к модели и сколько запросов нужно ленте."""
    ranker, rng = LinkRanker(client), random.Random(0)
    found = {company.id: ranker.candidates(company, items, end) for company in companies}
    # новости одной компании идут подряд, как в ленте: ее профиль модель разбирает один раз
    pairs = [(company, item) for company in rng.sample(companies, max(requests // 6, 1))
             for item in found[company.id][:6]]
    small = sum(len(LinkRanker(client, depth=SERVICE_DEPTH).candidates(company, items, end)) for company in companies)
    rows = {"M4, связи одной новости": [timed(ranker.ask, *pair) for pair in pairs[:requests]],
            "прямой выбор, вся лента": [timed(DirectChoice(client), company, items, end)
                                        for company in rng.sample(companies, max(requests // 4, 1))]}
    one = statistics.mean(rows["M4, связи одной новости"])
    notes = [f"глубина {depth} – {count / len(companies):.0f} запросов, {count / len(companies) * one / 60:.1f} мин"
             for depth, count in ((DEPTH, sum(map(len, found.values()))), (SERVICE_DEPTH, small))]
    return rows, f"Лента M4 без кэша: {'; '.join(notes)}."


def measure(requests: int = 0, db=None) -> str:
    items, _, end = load_set(report.SLICES / "dev.json", db)
    companies, embedder, client = list(load_profiles().values()), dense.make_embedder(), make_client()
    parts = [f"# Скорость\n\n{platform.system()} {platform.machine()}, новостей dev {len(items)}, "
             f"лент {len(companies)}.", table("Сервис", service(companies, end))]
    training = m5.trained(db, embedder)
    methods = run.methods(None, embedder, training.model if training else None)
    parts.append(table("Метод, лента dev", {
        name: [timed(method, company, items, end) for company in companies] for name, method in methods.items()}))
    if requests and not isinstance(client, OffClient):
        rows, note = model(client.client, companies, items, end, requests)
        parts += [table(f"Модель {client.model}, запрос без кэша", rows), note]
    return "\n\n".join(parts) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--requests", type=int, default=0)
    text = measure(parser.parse_args().requests)
    report.RESULTS.mkdir(exist_ok=True)
    (report.RESULTS / "speed.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
