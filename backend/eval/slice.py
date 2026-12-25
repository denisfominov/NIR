"""Замороженный срез новостей для эксперимента и деление на dev и test по времени.

Повтор одной новости из разных лент считается одной новостью: в срез идет главная запись группы, а число
источников сохраняется. Деление только по времени: dev – раньше границы, test – начиная с нее. Так настройка весов
на dev не видит новостей из будущего.

В репозиторий кладется манифест среза: id, источник, ссылка, заголовок, дата и отпечаток текста. Тексты
принадлежат изданиям и в манифест не попадают, их дает локальная база сборщика. Новости зарубежных лент читаются в
переводе на русский, к остальным добавляется начало статьи со страницы издания. Если текст в базе изменился после
среза, отпечаток это покажет.
"""

import hashlib
import json
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path

from backend.match.tags import news_text
from backend.news import fulltext, translate
from backend.news.store import connect

MANIFEST_FIELDS = ("id", "source_id", "url", "title", "published_at", "group_size")
WEEK = timedelta(days=7)


def weeks(start: datetime, end: datetime) -> list[tuple[datetime, datetime]]:
    """Недели части от конца к началу: [конец - 7 дней, конец), затем неделя раньше. Первая может быть короче."""
    found = []
    moment = end
    while moment > start:
        found.append((max(start, moment - WEEK), moment))
        moment -= WEEK
    return found[::-1]


def week_of(published: str, start: datetime, end: datetime) -> tuple[datetime, datetime] | None:
    return next(((a, b) for a, b in weeks(start, end) if a.isoformat() <= published < b.isoformat()), None)


def week_label(path: Path, published: str) -> str:
    """Неделя ленты, в которую попала новость: оценка дается для этой недели. `path` – манифест части."""
    if not path.exists():
        return ""
    manifest = read_manifest(path)
    found = week_of(published, datetime.fromisoformat(manifest["start"]), datetime.fromisoformat(manifest["end"]))
    return f"{found[0]:%d.%m}–{found[1]:%d.%m}" if found else ""


def text_hash(item) -> str:
    """Отпечаток текста, который видят методы: заголовок, анонс, начало статьи. По нему видно, что текст новости в
    локальной базе изменился после среза (другая главная запись группы, перевод, скачанная страница)."""
    return hashlib.sha256(news_text(item).encode()).hexdigest()[:16]


GAP = timedelta(minutes=45)                  # сборщик запускался раз в 10–30 минут, плюс несколько секунд работы


def collection_gaps(conn: sqlite3.Connection, start: datetime, end: datetime, longer_than: timedelta = GAP,
                    source: str | None = None) -> list:
    """Перерывы в сборе внутри периода: промежутки между удачными запусками дольше `longer_than`. Запуск удачный,
    если ответила хотя бы одна лента, а с `source` – если ответила эта лента. Пока компьютер спит, ленты с коротким
    окном теряют новости."""
    rows = conn.execute("SELECT started_at, errors FROM collect_runs WHERE sources_ok > 0 AND started_at >= ? "
                        "AND started_at < ? ORDER BY 1", (start.isoformat(), end.isoformat())).fetchall()
    runs = [datetime.fromisoformat(started) for started, errors in rows
            if source is None or source not in json.loads(errors or "{}")]
    edges = [start, *runs, end]
    return [(a.isoformat(timespec="minutes"), b.isoformat(timespec="minutes"))
            for a, b in zip(edges, edges[1:]) if b - a > longer_than]


def hours_lost(conn: sqlite3.Connection, start: datetime, end: datetime, sources) -> dict[str, float]:
    """Сколько часов периода каждая лента была в перерывах сбора дольше 45 минут."""
    hours = lambda gaps: sum((datetime.fromisoformat(b) - datetime.fromisoformat(a)).total_seconds()  # noqa: E731
                             for a, b in gaps) / 3600
    return {source: round(hours(collection_gaps(conn, start, end, source=source)), 1) for source in sources}


def write_manifest(items: list[dict], path: Path, **meta) -> None:
    """Манифест среза без текстов, с отпечатком текста, одна новость на строку. `meta` – параметры среза (даты,
    граница, перерывы в сборе)."""
    head = json.dumps({**meta, "count": len(items)}, ensure_ascii=False, default=str)
    rows = [json.dumps({**{f: item[f] for f in MANIFEST_FIELDS}, "text": text_hash(item)}, ensure_ascii=False)
            for item in items]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f'{head[:-1]}, "items": [\n' + ",\n".join(rows) + "\n]}\n", encoding="utf-8")


def read_manifest(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def restore(conn: sqlite3.Connection, manifest: dict) -> tuple[list[dict], list[str]]:
    """Новости манифеста с текстами из локальной базы и список id, которых в базе нет."""
    wanted = [entry["id"] for entry in manifest["items"]]
    found = {}
    for start in range(0, len(wanted), 500):
        chunk = wanted[start:start + 500]
        rows = conn.execute(f"SELECT * FROM news_items WHERE id IN ({', '.join('?' * len(chunk))})", chunk)
        found.update({row["id"]: dict(row) for row in rows})
    items = []
    for entry in manifest["items"]:
        if entry["id"] in found:
            items.append({**found[entry["id"]], "published_at": entry["published_at"],
                          "group_size": entry["group_size"]})
    missing = [news_id for news_id in wanted if news_id not in found]
    return translate.apply(conn, fulltext.apply(conn, items)), missing


def changed(items: list[dict], manifest: dict) -> list[str]:
    """Новости, текст которых отличается от записанного в манифесте."""
    expected = {entry["id"]: entry.get("text") for entry in manifest["items"]}
    return [item["id"] for item in items if expected.get(item["id"]) not in (None, text_hash(item))]


def load_set(path: Path, db: Path | None = None) -> tuple[list[dict], datetime, datetime]:
    """Новости части по ее манифесту, начало и конец периода. Если в базе есть не все новости среза, работа
    останавливается: иначе пустая база молча заменила бы результаты в `results/` нулями."""
    manifest = read_manifest(path)
    items, missing = restore(connect(db), manifest)
    if missing:
        raise SystemExit(f"в базе нет {len(missing)} новостей из {len(manifest['items'])} среза {path.stem}, файлы не "
                         "изменены. Нужна база, из которой сделан срез (NEWS_DB_PATH). Без нее таблицы пересчитывает "
                         f"команда: uv run python -m backend.eval.run report --set {path.stem} --from-runs")
    drift = changed(items, manifest)
    if drift:
        print(f"текст изменился после среза у {len(drift)} новостей из {len(items)}: ответы модели для них не из кэша")
    return items, datetime.fromisoformat(manifest["start"]), datetime.fromisoformat(manifest["end"])
