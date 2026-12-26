"""Сбор новостей: ленты, склейка повторов, страницы статей и перевод зарубежных новостей за последние сутки.

    uv run python -m backend.news.collect               # один сбор, его удобно запускать планировщиком системы
    uv run python -m backend.news.collect --every 10    # сбор раз в 10 минут, пока процесс не остановлен

Каждый сбор записывается в журнал (таблица `collect_runs`). По нему считаются перерывы, когда компьютер спал, и
страница ленты показывает, когда новости собирались последний раз. Лента хранит последние 15–700 записей, поэтому после
перерыва часть новостей может в ней уже не найтись: такие промежутки тоже попадают в журнал (`gaps`).
"""

import argparse
import itertools
import json
import time
import traceback
from datetime import datetime, timedelta, timezone

from backend.news import fulltext, translate
from backend.news.clean import clean_all
from backend.news.fetch import fetch_all
from backend.news.sources import SOURCES
from backend.news.store import REGROUP_DAYS, connect, regroup, save_items, utc_now

REFUSED = ("HTTP 403", "HTTP 429")
# столько не спрашиваем издание, которое отказало из-за частых запросов: пропускается один сбор. «Известия» отказывают
# в половине случаев, и доля не зависит от паузы (через 10 минут ответов 36 из 66, через полчаса 16 из 35)
REST = timedelta(minutes=15)


def log_run(conn, started_at: str, fetched=0, new_items=0, sources_ok=0, errors: dict | None = None,
            gaps: dict | None = None) -> None:
    errors = errors or {}
    conn.execute("INSERT INTO collect_runs (started_at, finished_at, fetched, new_items, sources_ok, sources_failed, "
                 "errors, gaps) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                 (started_at, utc_now(), fetched, new_items, sources_ok, len(errors),
                  json.dumps(errors, ensure_ascii=False), json.dumps(gaps or {})))


def refused(conn, now: datetime) -> dict[str, str]:
    """Ленты, которые за последние `REST` ответили отказом, и текст для журнала. Пропуск записывается другими словами,
    чем отказ, иначе он продлевал бы сам себя."""
    rows = conn.execute("SELECT errors FROM collect_runs WHERE started_at > ?", ((now - REST).isoformat(),)).fetchall()
    return {source: f"пропуск после {error}" for row in rows for source, error in json.loads(row["errors"]).items()
            if error in REFUSED}


def missed(conn, items: list[dict], now: datetime) -> dict[str, list[str]]:
    """{издание: [от, до]} – промежутки, новости которых могли пропасть: самая старая запись ленты вышла позже последней
    известной. Записи с временем из будущего бывают ошибкой издания и не учитываются."""
    oldest, found = {}, {}
    for item in items:
        if item["published_at"]:
            oldest[item["source_id"]] = min(item["published_at"], oldest.get(item["source_id"], item["published_at"]))
    for source, first in oldest.items():
        last = conn.execute("SELECT MAX(published_at) FROM news_items WHERE source_id = ? AND published_at <= ?",
                            (source, now.isoformat())).fetchone()[0]
        if last and first > last:
            found[source] = [last, first]
    return found


def collect_feeds(conn, fetch=fetch_all, now: datetime | None = None) -> dict:
    """Новые записи лент не старше недели. Лента, которая не ответила, попадает в журнал и не мешает остальным."""
    started_at, now = utc_now(), now or datetime.now(timezone.utc)
    skipped, since = refused(conn, now), (now - timedelta(days=REGROUP_DAYS)).isoformat()
    raw, statuses = fetch([source for source in SOURCES if source["id"] not in skipped])
    cleaned = clean_all(raw)
    items = [item for item in cleaned if not item["published_at"] or item["published_at"] >= since]
    errors = {status["source"]: status["error"] for status in statuses if not status["ok"]}
    found = {"fetched": len(items), "sources_ok": len(statuses) - len(errors)}
    errors |= skipped
    with conn:
        gaps = missed(conn, cleaned, now)
        found["new_items"] = save_items(conn, items)
        regroup(conn)
        log_run(conn, started_at, **found, errors=errors, gaps=gaps)
    return {**found, "sources_failed": len(errors)}


def collect(conn) -> dict:
    """Один сбор целиком. Без языковой модели зарубежные новости остаются на английском до следующего сбора."""
    return {**collect_feeds(conn), "pages": fulltext.fetch_recent(conn), "translated": translate.translate_recent(conn)}


def seconds_until_due(conn, minutes: float, now: datetime | None = None) -> float:
    """Сколько ждать до следующего сбора: после перезапуска процесса лишнего сбора нет."""
    last = conn.execute("SELECT finished_at FROM collect_runs ORDER BY id DESC LIMIT 1").fetchone()
    if last is None:
        return 0.0
    due = datetime.fromisoformat(last[0]) + timedelta(minutes=minutes)
    return max(0.0, (due - (now or datetime.now(timezone.utc))).total_seconds())


def collect_forever(conn, minutes: float, collect=collect, log=print, runs: int | None = None) -> None:
    """Повторяет сбор каждые `minutes` минут. Ошибка записывается в журнал и не останавливает цикл."""
    for _ in itertools.count() if runs is None else range(runs):
        time.sleep(seconds_until_due(conn, minutes))
        started_at = utc_now()
        try:
            log(f"{started_at} {collect(conn)}")
        except Exception:                                 # noqa: BLE001 – следующий сбор может пройти
            log(f"{started_at} сбор не удался\n{traceback.format_exc()}")
            with conn:
                log_run(conn, started_at, errors={"run": "failed"})


def main(argv=None):
    parser = argparse.ArgumentParser(description="Сбор новостей")
    parser.add_argument("--every", type=float, metavar="МИНУТ", help="повторять сбор раз в столько минут")
    args = parser.parse_args(argv)
    conn = connect()
    if args.every is None:
        print(utc_now(), collect(conn))
        return
    try:
        collect_forever(conn, args.every)
    except KeyboardInterrupt:
        print("сбор остановлен")


if __name__ == "__main__":
    main()
