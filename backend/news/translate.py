"""Перевод новостей зарубежных лент на русский язык.

Профили компаний, словарь факторов и запрос BM25 написаны по-русски, поэтому английскую новость методы по словам
почти не находят, а языковая модель находит. Чтобы сравнение было честным, заголовок и текст зарубежных новостей
один раз переводятся той же локальной моделью и хранятся в таблице `translations`. Оригинал в `news_items` не
меняется. При чтении среза перевод подставляется вместо оригинала, его видят все методы и разметчик.

    uv run python -m backend.news.translate --since 2026-12-15

Перевод идет по одной новости, ответы модели кэшируются, повторный запуск переводит только новые новости.
Qwen иногда посреди ответа переходит на китайский. Такой перевод не сохраняется, новость переводится запасной
моделью (по умолчанию qwen2.5:7b-instruct), а если не вышло и у нее – остается на английском. Неудача записывается
строкой с пустым заголовком: сборщик пробует такую новость снова только через `REST`.
"""

import argparse
import math
import re
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx

from backend.config import get_settings
from backend.llm import turn
from backend.llm.client import MAX_ERRORS_IN_ROW, LLMUnavailable, make_client, parse_json
from backend.news.sources import ENGLISH
from backend.news.store import connect, utc_now

PROMPT = (Path(__file__).parent.parent / "llm" / "prompts" / "translate_v1.md").read_text(encoding="utf-8")
MAX_CHARS = 600
FALLBACK = "qwen2.5:7b-instruct"
RECENT_LIMIT = 20      # новостей за один сбор: около 4 минут, меньше интервала сборщика
ENOUGH = 300           # секунд: если моделью долго занят пользователь, остальное переведет следующий сбор
REST = timedelta(hours=6)     # сборщик не повторяет неудачный перевод раньше: ответ модели обычно тот же


# индийские издания считают в лакхах (сто тысяч) и крорах (десять миллионов)
UNITS = {"lakh crore": 10 ** 12, "crore": 10 ** 7, "cr": 10 ** 7, "lakh": 10 ** 5}
SIZES = ((10 ** 12, " трлн"), (10 ** 9, " млрд"), (10 ** 6, " млн"), (10 ** 3, " тыс."))
NUMBER = r"\d[\d,]*(?:\.\d+)?"
INDIAN = re.compile(rf"(?:({NUMBER})(\s*(?:-|–|to)\s*))?({NUMBER})[\s-]*(lakh\s+crore|crore|cr|lakh)\b", re.I)


def usual_units(text: str) -> str:
    """Суммы в миллионах и миллиардах вместо крор и лакхов. «Rs 1,650 crore» – 16,5 миллиарда рупий, а модель писала 165
    миллиардов. С английским «16.5 billion» она тоже ошибалась, поэтому сумма записана сразу по-русски."""
    def spelled(found: re.Match) -> str:
        unit = UNITS[" ".join(found[4].lower().split())]
        first, last = (float(part.replace(",", "")) * unit if part else 0 for part in (found[1], found[3]))
        size, name = next(((size, name) for size, name in SIZES if last >= size), (1, ""))
        figure = [f"{value / size:.6g}".replace(".", ",") for value in (first, last)]
        return (figure[0] + found[2] if found[1] else "") + figure[1] + name
    return INDIAN.sub(spelled, text)


def messages(item) -> list[dict]:
    text = " ".join(part for part in (item["summary"], item["body"]) if part)
    title, text = usual_units(item["title"]), usual_units(text)[:MAX_CHARS]
    return [{"role": "system", "content": PROMPT},
            {"role": "user", "content": f"Переведи на русский.\nЗаголовок: {title}\nТекст: {text}"}]


def untranslated(conn, since: str = "", rest: timedelta = timedelta(0)) -> list[dict]:
    """Зарубежные новости, собранные после `since` и не переведенные, кроме тех, что не удалось перевести за последнее
    время `rest`. По времени выхода отбирать нельзя: CGTN отдает часть новостей позже чем через сутки."""
    marks = ", ".join("?" * len(ENGLISH))
    rows = conn.execute(
        f"SELECT i.* FROM news_items i LEFT JOIN translations t ON t.item_id = i.id "
        f"WHERE (t.item_id IS NULL OR t.title = '' AND t.created_at <= ?) "
        f"AND i.source_id IN ({marks}) AND i.fetched_at >= ? "
        "ORDER BY COALESCE(i.published_at, i.fetched_at) DESC, i.id",
        ((datetime.now(timezone.utc) - rest).isoformat(), *sorted(ENGLISH), since)).fetchall()
    return [dict(row) for row in rows]


def is_russian(text: str) -> bool:
    """Перевод без кириллицы или с иероглифами – сбой модели (она иногда переходит на китайский)."""
    return bool(re.search("[а-яё]", text, re.I)) and not re.search("[\u3040-\u30ff\u4e00-\u9fff]", text)


def attempt(client, item) -> tuple[str, str] | None:
    """Заголовок и текст перевода или None, если модель не справилась. Если сервера нет, прогон останавливается."""
    try:
        answer = parse_json(client.chat(messages(item)))
    except LLMUnavailable as error:
        if isinstance(error.__cause__, httpx.ConnectError):
            raise
        return None
    title, summary = str(answer.get("title") or "").strip(), str(answer.get("summary") or "").strip()
    if not is_russian(title) or (summary and not is_russian(summary)):
        return None
    return title, summary


def in_turn(client, fallback, item, until: float) -> tuple[str, tuple[str, str] | None] | None:
    """Модель и ее перевод. Если модель понадобилась пользователю, ответ обрывается и новость переводится снова. None –
    до момента `until` модель не освободилась."""
    while turn.wait(until):
        try:
            model, result = client.model, attempt(client, item)
            if result is None and fallback is not None:
                model, result = fallback.model, attempt(fallback, item)
            return model, result
        except turn.Taken:
            continue
    return None


def translate(conn, client, since: str = "", fallback=None, log=print, limit: int | None = None,
              rest: timedelta = timedelta(0), until: float = math.inf) -> dict[str, int]:
    """Переводит новые зарубежные новости начиная со свежих, при неудаче – запасной моделью. После `until` по часам
    `time.monotonic` новый перевод не начинается."""
    done = errors_in_row = 0
    failed = []
    for item in untranslated(conn, since, rest)[:limit]:
        if (found := in_turn(client, fallback, item, until)) is None:
            break
        model, result = found
        if result is None:
            failed.append(item["id"])
            errors_in_row += 1
            if errors_in_row >= MAX_ERRORS_IN_ROW * 3:
                raise LLMUnavailable("перевод не удался много раз подряд, сервер модели, похоже, недоступен")
            continue
        errors_in_row = 0
        with conn:
            conn.execute("INSERT OR REPLACE INTO translations VALUES (?, ?, ?, ?, ?)",
                         (item["id"], model, *result, utc_now()))
        done += 1
        if done % 50 == 0:
            log(f"переведено {done}")
    with conn:
        conn.executemany("INSERT INTO translations VALUES (?, ?, '', '', ?) ON CONFLICT(item_id) DO UPDATE SET "
                         "created_at = excluded.created_at WHERE title = ''",
                         [(item_id, client.model, utc_now()) for item_id in failed])
    return {"translated": done, "failed": len(failed)}


def make_clients(fallback: str = FALLBACK):
    settings = get_settings()
    if settings.llm_backend == "off":
        raise LLMUnavailable("языковая модель выключена")
    return tuple(make_client(settings, model, tick=turn.stop) if model is not None else None
                 for model in ("", fallback or None))


def translate_recent(conn, hours: int = 24, limit: int = RECENT_LIMIT) -> dict[str, int] | str:
    """Перевод новостей, собранных за последние сутки: его вызывает сборщик после каждого сбора. Без модели сбор
    продолжается, новости остаются на английском до следующего запуска."""
    since = (datetime.now(timezone.utc) - timedelta(hours=hours)).isoformat(timespec="seconds")
    try:
        client, fallback = make_clients()
        return translate(conn, client, since, fallback, log=lambda _: None, limit=limit, rest=REST,
                         until=time.monotonic() + ENOUGH)
    except LLMUnavailable as error:
        return str(error)


def apply(conn, items: list[dict]) -> list[dict]:
    """Подставляет перевод вместо оригинала. Оригинальный заголовок остается в `title_original`."""
    ids = [item["id"] for item in items if item.get("source_id") in ENGLISH]
    found = {}
    for start in range(0, len(ids), 500):
        chunk = ids[start:start + 500]
        rows = conn.execute(f"SELECT * FROM translations WHERE item_id IN ({', '.join('?' * len(chunk))})", chunk)
        found.update({row["item_id"]: row for row in rows})
    result = []
    for item in items:
        row = found.get(item["id"])
        if row and row["title"]:
            item = {**item, "title_original": item["title"], "title": row["title"], "summary": row["summary"],
                    "body": ""}
        result.append(item)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description="Перевод новостей зарубежных лент на русский")
    parser.add_argument("--since", default="", help="дата, с которой переводить, например 2026-12-15")
    parser.add_argument("--fallback", default=FALLBACK, help="запасная модель, пустая строка – без нее")
    args = parser.parse_args(argv)
    try:
        client, fallback = make_clients(args.fallback)
        print(translate(connect(), client, args.since, fallback))
    except LLMUnavailable as error:
        raise SystemExit(str(error)) from None


if __name__ == "__main__":
    main()
