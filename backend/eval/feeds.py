"""Что добавили в ленту отраслевые издания. Пишет `results/feeds.md`.

    uv run python -m backend.eval.feeds                 # до 40 минут, если новости еще не проверены

Для каждой компании берутся первые 100 новостей M3 за три дня до последнего сбора: по всем лентам и без новостей, о
которых написали только отраслевые издания. Модель отвечает, как событие связано с компанией
(`backend/match/context.py`), и сравнивается число новостей с прямой связью. Оценок судьи здесь нет, важность новостей
замер не показывает.
"""

from collections import Counter
from datetime import datetime, timedelta

from backend.company.load import load_profiles
from backend.eval import judge, metrics, report
from backend.llm.client import make_client
from backend.match import context
from backend.match.score import rank
from backend.news.sources import INDUSTRY, TITLES
from backend.news.store import connect
from backend.news.window import load_window

DAYS, TOPS = 3, (20, 100)
DIRECT = 1.5               # с этого балла событие относится к рынку компании или к ней самой, 1 – только к отрасли


def direct(ids: list[str], scores: dict[str, float]) -> list[str]:
    return [news_id for news_id in ids if scores.get(news_id, 0) >= DIRECT]


def write(rows: dict[str, tuple], sources: Counter, at: datetime, count: int, added: int) -> str:
    """`rows` – {компания: (первые новости по всем лентам, они же без отраслевых, баллы связи)}."""
    lines = ["# Отраслевые издания", "",
             f"Новости за {DAYS} дня до {at:%d.%m.%Y %H:%M} UTC: {count}, только в отраслевых изданиях {added}. "
             f"Компаний {len(rows)}. Прямая связь – ответ модели не ниже {DIRECT} из 3.", "",
             "| Первые новости M3 | с прямой связью, все ленты | без отраслевых | разность (95% интервал) |",
             "|---|---|---|---|"]
    for top in TOPS:
        now, before = ([len(direct(row[side][:top], row[2])) for row in rows.values()] for side in (0, 1))
        mean, low, high = metrics.paired_bootstrap_difference(now, before)
        lines.append(f"| {top} | {sum(now) / len(rows):.1f} | {sum(before) / len(rows):.1f} | "
                     f"{mean:+.1f} ({low:+.1f}…{high:+.1f}) |")
    lines += ["", "Прямых связей по изданиям: " + ", ".join(f"{TITLES.get(name, name)} {n}" for name, n
                                                           in sources.most_common()) + ".", ""]
    text = "\n".join(lines)
    (report.RESULTS / "feeds.md").write_text(text, encoding="utf-8")
    return text


def main() -> None:
    conn, client = connect(), make_client()
    last = conn.execute("SELECT MAX(finished_at) FROM collect_runs WHERE sources_ok > 0").fetchone()[0]
    judge.need(int(last is not None), 1, "последний сбор")
    now = datetime.fromisoformat(last)
    items = load_window(conn, now - timedelta(days=DAYS), now)
    names, by_id = {source["name"] for source in INDUSTRY}, {item["id"]: item for item in items}
    added = {item["id"] for item in items if set(item["sources"]) <= names}
    rows, sources = {}, Counter()
    for cid, company in load_profiles().items():
        found = [match.news_id for match in rank(company, items, now, k=len(items))]
        first, before = found[:TOPS[-1]], [news_id for news_id in found if news_id not in added][:TOPS[-1]]
        scores = context.read(client, company, [by_id[news_id] for news_id in dict.fromkeys(first + before)])
        rows[cid] = (first, before, scores)
        sources.update(by_id[news_id]["source_id"] for news_id in direct(first, scores) if news_id in added)
    print(write(rows, sources, now, len(items), len(added)))


if __name__ == "__main__":
    main()
