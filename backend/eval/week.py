"""Лента за неделю, как она открывается на странице, против BM25. Пишет `results/week.md`.

    uv run python -m backend.eval.week                                  # таблица по сохраненным лентам и баллам
    NEWS_DB_PATH=news.db uv run python -m backend.eval.week build       # ленты, нужны база и модель
    NEWS_DB_PATH=news.db uv run python -m backend.eval.week grade       # баллы судьи

Остальные проверки идут на лентах за два–четыре дня, а страница по умолчанию показывает неделю и старит новости
медленнее (`feed.aged`). Здесь неделя до 27.12.2026 00:00 по Москве, профили 24 компаний, оценивает судья,
откалиброванный по оценкам человека (`backend/eval/calibrated.py`). Условие записано до расчета: главное сравнение –
страница и BM25. Остальные строки показывают, что дают поправка на возраст и конкуренты из справочника.
"""

import json
import sys
from contextlib import closing
from datetime import datetime, timedelta, timezone

from backend.company import store
from backend.company.load import load_profiles
from backend.config import get_settings
from backend.eval import calibrated, judge, metrics, report
from backend.eval.analogs import patient
from backend.llm.client import make_client
from backend.match import context
from backend.match.bm25 import by_bm25
from backend.match.score import Weights
from backend.news.store import connect
from backend.news.window import load_window
from backend.service import feed, meaning

SAVED = report.RESULTS / "week.json"
END, HOURS = datetime(2026, 12, 26, 21, tzinfo=timezone.utc), 168
WORDS, PAGE = "M1 BM25", "страница сервиса"
WAYS = {PAGE: (112, True), "полураспад 48 часов": (48, True), "без поправки на возраст": (None, True),
        "без конкурентов из справочника": (112, False)}     # полураспад балла и нужны ли конкуренты


def ranked(client, company, items, half_life: float | None, rivals: bool) -> list[str]:
    """Первая десятка страницы без отметок пользователя и без сворачивания похожих новостей."""
    company, by_id = store.with_competitors(company) if rivals else company, {item["id"]: item for item in items}
    weights = Weights(half_life_hours=half_life)
    words = feed.by_profile(company, items, END, weights=weights)
    found, near, first = feed.candidates({"news": words, "near": feed.by_meaning(company, items, END, words, weights)},
                                         feed.guess_weights(company), context.DEPTH)
    scores = context.read(client, company, [by_id[news_id] for news_id in first])
    ordered = feed.by_context(feed.checked(found, near, first, scores), scores)
    return [entry["id"] for entry in ordered
            if not entry["market"] and scores.get(entry["id"], context.NEUTRAL) >= context.ALIEN][:10]


def build(data: dict) -> None:
    with closing(connect()) as conn:
        items = load_window(conn, END - timedelta(hours=HOURS), END)
    meaning.prepare(items)
    client = make_client()
    for cid, company in load_profiles().items():
        tops = data["tops"].setdefault(cid, {WORDS: by_bm25(company, items, END, 10)})
        for name, how in WAYS.items():
            if name not in tops:
                tops[name] = ranked(client, company, items, *how)
        save(data)


def grade(data: dict) -> None:
    client, profiles = make_client(model=get_settings().judge_model), load_profiles()
    with closing(connect()) as conn:
        for cid, tops in data["tops"].items():
            for news_id in dict.fromkeys(one for top in tops.values() for one in top):
                if data["scores"].get(f"{cid}/{news_id}") is None:
                    news = judge.load_news(conn, news_id)
                    data["scores"][f"{cid}/{news_id}"] = patient(
                        lambda cid=cid, news=news: calibrated.score(client, profiles[cid], news, "20.12–26.12"))
            save(data)


def save(data: dict) -> None:
    SAVED.write_text(json.dumps(data, ensure_ascii=False) + "\n", encoding="utf-8")


def write(data: dict) -> str:
    tops, grades = data["tops"], calibrated.graded(data["scores"], data["tops"])
    scores = {way: [metrics.ndcg_at_k(tops[cid][way], grades[cid], 10) for cid in tops] for way in [WORDS, *WAYS]}
    lines = ["# Лента за неделю до 27.12.2026", "",
             f"Компаний {len(tops)}, пар с баллом судьи {len(data['scores'])}, p без поправки.", "",
             "| Лента | nDCG@10 | Важных в десятках | Не о компании | Разность с BM25 (95% интервал) | p | Разность со "
             "страницей (95% интервал) | p |", "|---" * 8 + "|"]
    for way, found in scores.items():
        shown = [grades[cid].get(news_id, 0) for cid in tops for news_id in tops[cid][way]]
        cells = []
        for base in (WORDS, PAGE):
            diff, low, high = metrics.paired_bootstrap_difference(found, scores[base])
            p = report._p(metrics.paired_permutation_test(found, scores[base]))
            cells.append("– | –" if way == base else f"{diff:+.3f} ({low:+.3f}…{high:+.3f}) | {p}")
        lines.append(f"| {way} | {sum(found) / len(found):.3f} | "
                     f"{sum(one >= metrics.RELEVANT_FROM for one in shown)} из {len(shown)} | "
                     f"{shown.count(0) / len(shown):.0%} | {' | '.join(cells)} |")
    text = "\n".join([*lines, ""])
    SAVED.with_suffix(".md").write_text(text, encoding="utf-8")
    return text


if __name__ == "__main__":
    kept = json.loads(SAVED.read_text(encoding="utf-8")) if SAVED.exists() else {"tops": {}, "scores": {}}
    steps = {"build": build, "grade": grade}
    steps[sys.argv[1]](kept) if sys.argv[1:] else print(write(kept))
