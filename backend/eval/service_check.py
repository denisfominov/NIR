"""Последние изменения сервиса на днях, которых не было ни в dev, ни в test.

    NEWS_DB_PATH=news-fresh.db uv run python -m backend.eval.service_check
    uv run python -m backend.eval.service_check --from-runs      # таблица по сохраненным лентам, без базы и моделей

Сервис проверяет новости моделью до показа (`backend/match/context.py`), ищет не только слова профиля, но и конкурентов
и новости, близкие по смыслу (`backend/service/meaning.py`), а новости с похожими заголовками показывает одним местом
(`feed.similar`). Все это выбрано на dev, здесь варианты сравниваются на новостях 22–23 декабря. Ленты строятся на конец
периода, первые десятки всех вариантов оценивает тот же судья по тому же промпту. Новости, которые добавил поиск по
смыслу, в десятку почти не попадают, поэтому судья оценивает все, что из них принял сервис, на каком бы месте они ни
стояли: поиск остается, если не меньше `USEFUL` из них связаны с компанией. Новости, которые пользователь к этому
времени уже отметил в сервисе, исключены. Ленты и оценки лежат в `results/service-check.json`, таблица – в
`results/service-check.md`. Прерванный расчет продолжается с того же места: ответы моделей берутся из кэша.
"""

import argparse
import json
from contextlib import closing
from datetime import datetime, timezone

from backend.company import store
from backend.company.load import load_profiles
from backend.config import get_settings
from backend.eval import judge, metrics, report
from backend.eval.baselines import by_name
from backend.llm.client import LLMUnavailable, make_client
from backend.match import context
from backend.match.bm25 import by_bm25
from backend.match.score import rank
from backend.news.store import connect
from backend.news.window import load_window
from backend.service import feed, meaning

START, END = datetime(2026, 12, 22, tzinfo=timezone.utc), datetime(2026, 12, 24, tzinfo=timezone.utc)
SAVED = report.RESULTS / "service-check.json"
PLAIN, CHECKED, SERVICE = "M3 профиль", "M3 и контекст", "Лента сервиса: еще конкуренты и поиск по смыслу"
SIMILAR, WORDS = "M3, похожие новости вместе", "M1 BM25"
SEEN = {"k2tool": {"48f53e07cd0fa251", "b585aa0b1d3add2a", "c82c92d63f512a69"}, "magnit": {"6bf6d58d44c405e4"}}
FIRST = 20                                            # среди скольких первых новостей M3 считаются убранные
USEFUL = 0.5                                          # граница записана до запуска
FAILED = 20                                           # столько ответов судьи может оборваться


def by_profile(company, news, now, k: int = 10) -> list[str]:
    return [match.news_id for match in rank(company, news, now, k)]


def together(company, news, now) -> tuple[list[str], list[str]]:
    """Первые десять видимых новостей ленты «По профилю» и похожие, убранные под них."""
    found = feed.by_profile(company, news, now)[:feed.LONGEST]
    under = feed.similar(found)
    first = [entry["id"] for entry in found if entry["id"] not in under][:10]
    return first, [news_id for news_id, lead in under.items() if lead in first]


def candidates(company, news, now) -> tuple[list[dict], list[dict], list[str]]:
    """Что сервис отбирает для проверки моделью, см. `feed.candidates`."""
    meaning.prepare(news)
    words = feed.by_profile(company, news, now)
    return feed.candidates({"news": words, "near": feed.by_meaning(company, news, now, words)},
                           feed.guess_weights(company), context.DEPTH)


class ServiceRanker:
    """Лента «По профилю», как ее строит сервис, но без отметок пользователя и без сворачивания похожих новостей."""

    def __init__(self, client):
        self.client = client
        # новости, которые в последнюю ленту добавил поиск по смыслу, и те из них, где слова профиля все же есть
        self.accepted, self.worded = [], []
        self.scores, self.arranged = {}, None             # баллы новостей последней ленты и доводы для feed.arrange

    def __call__(self, company, news, now, k: int = 10) -> list[str]:
        company, by_id = store.with_competitors(company), {item["id"]: item for item in news}
        found, near, first = candidates(company, news, now)
        scores = context.read(self.client, company, [by_id[news_id] for news_id in first])
        accepted = [entry for entry in near if scores.get(entry["id"], 0) >= feed.NOTICED]
        self.accepted = [entry["id"] for entry in accepted]
        self.worded = [entry["id"] for entry in accepted if any(why["quote"] for why in entry["why"])]
        ordered = feed.by_context(feed.checked(found, near, first, scores), scores)
        self.arranged = (found, near, first, scores)
        self.scores = {entry["id"]: entry["score"] for entry in ordered}
        return [entry["id"] for entry in ordered
                if not entry["market"] and scores.get(entry["id"], context.NEUTRAL) >= context.ALIEN][:k]


def variants(client) -> dict:
    """Метод каждой строки таблицы."""
    return {PLAIN: by_profile, CHECKED: context.ContextRanker(client), SERVICE: ServiceRanker(client),
            WORDS: by_bm25}


def build(data: dict) -> None:
    """Ленты всех компаний. Файл сохраняется после каждой."""
    client = make_client()
    with closing(connect()) as conn:
        every = load_window(conn, START, END)
    judge.need(len(every), data.get("news", 1), "22–23.12")
    data["news"], methods = len(every), variants(client)
    for cid, company in load_profiles().items():
        news = [item for item in every if item["id"] not in SEEN.get(cid, ())]
        feeds = {name: method(company, news, END, k=100) for name, method in methods.items()}
        data["extra"][cid] = [news_id for news_id in feeds[PLAIN][:FIRST] if news_id not in feeds[CHECKED]]
        data["near"][cid], data["worded"][cid] = methods[SERVICE].accepted, methods[SERVICE].worded
        feeds[SIMILAR], data["under"][cid] = together(company, news, END)
        data["tops"][cid] = {name: found[:10] for name, found in feeds.items()}
        save(data)
        print(company.name, flush=True)


def assess(data: dict) -> None:
    """Оценки судьи новостям из первых десяток. Если сервер оборвал ответ, пара остается без оценки."""
    client, profiles, failed = make_client(model=get_settings().judge_model), load_profiles(), 0
    week = f"{START:%d.%m}–{END:%d.%m}"
    with closing(connect()) as conn:
        for cid, feeds in data["tops"].items():
            known = data["grades"].setdefault(cid, {})
            shown = {news_id for found in feeds.values() for news_id in found}
            shown |= {*data["under"][cid], *data["extra"][cid], *data["near"][cid]}
            for news_id in sorted(shown - set(known)):
                item = judge.load_news(conn, news_id)
                try:
                    grade, _ = judge.grade(client, profiles[cid], item, week)
                except LLMUnavailable:
                    failed += 1
                    if failed > FAILED:                   # не одна новость, а сам сервер
                        raise
                    continue
                if grade is not None:
                    known[news_id] = grade
                    data["pairs"][news_id] = {"title": item["title"], "url": item["url"]}
            save(data)


def mark_named(data: dict) -> None:
    """Какие из оцененных новостей называют компанию: остальные поиск по названию найти не может."""
    with closing(connect()) as conn:
        every = load_window(conn, START, END)
    for cid, company in load_profiles().items():
        known = data["grades"][cid]
        data["named"][cid] = by_name(company, [item for item in every if item["id"] in known], END, len(known))


def save(data: dict) -> None:
    SAVED.write_text(json.dumps(data, ensure_ascii=False) + "\n", encoding="utf-8")


def _difference(ours: list[float], theirs: list[float]) -> str:
    mean, low, high = metrics.paired_bootstrap_difference(ours, theirs)
    p = metrics.paired_permutation_test(ours, theirs)
    return f"{mean:+.3f} ({low:+.3f}…{high:+.3f}), p {'< 0.001' if p < 0.001 else f'= {p:.3f}'}"


def write(data: dict) -> str:
    grades, tops = data["grades"], data["tops"]
    order = sorted(cid for cid, known in grades.items() if any(known.values()))
    names = list(next(iter(tops.values())))
    scores = {name: [metrics.ndcg_at_k(tops[cid][name], grades[cid], 10) for cid in order] for name in names}
    total = sum(map(report.important, grades.values()))
    empty = {(cid, news_id) for cid, feeds in tops.items() for found in feeds.values() for news_id in found
             if news_id not in grades[cid]}
    extra, near, worded = ([grades[cid][news_id] for cid, found in data[part].items() for news_id in found
                            if news_id in grades[cid]] for part in ("extra", "near", "worded"))
    linked, rows = sum(grade > 0 for grade in near), []
    hidden = {(cid, news_id) for cid, known in grades.items() for news_id, grade in known.items()
              if grade >= metrics.RELEVANT_FROM and news_id not in data["named"][cid]}
    bases = [base for base in (PLAIN, CHECKED, WORDS) if base in names]
    for name in names:
        shown = [(cid, news_id) for cid, feeds in tops.items()
                 for news_id in feeds[name] + (data["under"][cid] if name == SIMILAR else [])]
        found = sum(grades[cid].get(news_id, 0) >= metrics.RELEVANT_FROM for cid, news_id in shown)
        alien = sum(not grades[cid].get(news_id) for cid, news_id in shown) / len(shown)
        low, high = metrics.bootstrap_interval(scores[name])
        versus = ["–" if name == base else _difference(scores[name], scores[base]) for base in bases]
        rows.append(f"| {name} | {sum(scores[name]) / len(order):.3f} ({low:.3f}–{high:.3f}) | {' | '.join(versus)} | "
                    f"{found} из {total} | {len(hidden.intersection(shown))} из {len(hidden)} | {alien:.1%} |")
    lines = ["# Изменения сервиса на новых днях", "",
             f"Новости с {START:%d.%m} до {END:%d.%m.%Y} (UTC), {data['news']} без повторов. Компаний с оценками выше "
             f"нуля: {len(order)}. Пар, оцененных судьей: {sum(map(len, grades.values()))}, без оценки: {len(empty)}, "
             f"они считаются неважными. В строке «{SIMILAR}» важные считаются вместе с убранными, поэтому "
             "новостей в ней больше десяти на компанию. Значения p – парный перестановочный тест без поправки на "
             "число сравнений.", "",
             "| Вариант | nDCG@10 (95% интервал) | " +
             "".join(f"разность с «{base}» (95% интервал) | " for base in bases) +
             "важных в десятках | из них без названия компании | не о компании |",
             "|---" * (5 + len(bases)) + "|", *rows, "",
             f"Из первых {FIRST} новостей M3 проверка убрала {sum(map(len, data['extra'].values()))}, с оценкой судьи "
             f"{len(extra)}, важных среди них {sum(grade >= metrics.RELEVANT_FROM for grade in extra)}.", "",
             f"Поиск по смыслу добавил в ленты новостей с оценкой: {len(near)}, у {len(worded)} из них слова профиля "
             f"есть, но в первую сотню по словам они не вошли. Связаны с компанией {linked}, важных "
             f"{sum(grade >= metrics.RELEVANT_FROM for grade in near)}. Поиск "
             f"{'остается' if near and linked >= USEFUL * len(near) else 'не прошел границу'}: нужно, чтобы связанными "
             f"были не меньше {USEFUL:.0%}.", ""]
    text = "\n".join(lines)
    (report.RESULTS / "service-check.md").write_text(text, encoding="utf-8")
    return text


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--from-runs", action="store_true", help="пересчитать таблицу по сохраненным лентам и оценкам")
    ready = parser.parse_args().from_runs
    data = {"tops": {}, "under": {}, "extra": {}, "near": {}, "worded": {}, "grades": {}, "pairs": {}, "named": {}}
    if SAVED.exists():
        data |= json.loads(SAVED.read_text(encoding="utf-8"))
    if not ready:
        build(data)
        assess(data)
        mark_named(data)
        save(data)
    print(write(data))


if __name__ == "__main__":
    main()
