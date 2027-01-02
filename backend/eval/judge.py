"""Разметка моделью-судьей и ее проверка по выборке, размеченной человеком.

Судья получает то же, что разметчик на странице разметки: профиль компании, неделю и новость (заголовок, анонс,
начало статьи), и ставит оценку 0–3 по той же шкале (`data/labels/README.md`). Судья – модель другого семейства, чем
в M4 (`JUDGE_MODEL`), иначе M4 оценивала бы сама себя.

    uv run python -m backend.eval.run judge --set dev

Перед разметкой создается `<набор>-check/`: по `CHECK_PER_COMPANY` случайных пар каждой компании без оценок, туда же
переносятся пары, уже размеченные человеком. Человек размечает эту выборку на странице разметки, согласие с судьей
считается каппой Коэна (`agreement --set dev`). Ответы судьи кэшируются, как и ответы M4.

С ключом `--second` те же пары размечает вторая модель (`SECOND_JUDGE_MODEL`), ее оценки лежат в `second/<набор>/`. В
основные таблицы они не входят: отчет показывает рядом, меняется ли с ними порядок методов.
"""

import hashlib
import random
import sqlite3
from pathlib import Path

from backend.company.load import load_profiles
from backend.eval import labels
from backend.llm.client import LLMUnavailable, parse_json
from backend.match.links import profile_facts
from backend.news import fulltext, translate

PROMPT_VERSION = "judge_v3"
PROMPT = Path(__file__).resolve().parents[1] / "llm" / "prompts" / f"{PROMPT_VERSION}.md"
BODY_CHARS = 1500  # столько начала статьи видит разметчик
CHECK_PER_COMPANY = 4
MODEL_NOTE = "модель: "


def load_news(conn: sqlite3.Connection, news_id: str) -> dict | None:
    """Новость в том виде, в каком ее видит разметчик: с текстом статьи и переводом."""
    row = conn.execute("SELECT * FROM news_items WHERE id = ?", (news_id,)).fetchone()
    if row is None:
        return None
    return translate.apply(conn, fulltext.apply(conn, [dict(row)]))[0]


def need(have: int, total: int, what: str) -> None:
    """Останавливает расчет, если в базе не все нужные новости: иначе готовый результат молча заменила бы пустая
    таблица."""
    if have < total:
        lost = f"{total - have} новостей из {total}" if have else "нужных новостей"
        raise SystemExit(f"в базе нет {lost} ({what}), файлы не изменены. Нужна база, на которой сделан расчет "
                         "(NEWS_DB_PATH)")


def messages(company, news: dict, week: str = "", chars: int = BODY_CHARS) -> list[dict]:
    facts = "\n".join(fact.text for fact in profile_facts(company))
    body = (news.get("full") if chars > BODY_CHARS else "") or news.get("body") or ""
    parts = [news.get("title", ""), news.get("summary", ""), body[:chars]]
    text = "\n".join(dict.fromkeys(part for part in parts if part))
    user = (f"Компания: {company.name}\n{company.description}\n{facts}\n\n"
            f"Неделя: {week or 'не указана'}\nИсточник: {news.get('source', '')}\n\nНовость:\n{text}")
    return [{"role": "system", "content": PROMPT.read_text(encoding="utf-8")}, {"role": "user", "content": user}]


def grade(client, company, news: dict, week: str = "", chars: int = BODY_CHARS) -> tuple[int | None, str]:
    """Оценка судьи и его пояснение. Ответ без оценки 0–3 – None."""
    answer = parse_json(client.chat(messages(company, news, week, chars)))
    value = answer.get("grade")
    if isinstance(value, str) and value.strip().isdigit():
        value = int(value)
    if not isinstance(value, int) or isinstance(value, bool) or value not in labels.GRADES:
        return None, ""
    return value, str(answer.get("why", "")).strip()


def is_human(row: dict) -> bool:
    return row["grade"] != "" and not row["note"].startswith(MODEL_NOTE)


def make_check(folder: Path, per_company: int = CHECK_PER_COMPANY, seed: str = "check") -> int:
    """Выборка для проверки судьи: пары, уже размеченные человеком, и случайные пары до `per_company` на компанию.
    Выбор воспроизводим, повторный вызов ничего не меняет. Возвращает число пар в выборке."""
    target = folder.with_name(folder.name + "-check")
    total = 0
    for path in sorted(folder.glob("*.csv")):
        check = target / path.name
        if check.exists():
            total += len(labels.read_rows(check))
            continue
        rows = labels.read_rows(path)
        human = [row for row in rows if is_human(row)]
        rest = sorted(row["news_id"] for row in rows if not is_human(row))
        rng = random.Random(int(hashlib.sha256(f"{seed}:{path.stem}".encode()).hexdigest(), 16))
        picked = rng.sample(rest, max(0, min(len(rest), per_company - len(human))))
        chosen = [{**row} for row in human] + [{"news_id": news_id, "grade": "", "note": ""} for news_id in picked]
        labels.write_rows(check, chosen)
        total += len(chosen)
    return total


def judge_set(folder: Path, client, conn: sqlite3.Connection, week=lambda published: "",
              check: bool = True) -> dict[str, int]:
    """Судья размечает все пары набора, оценки человека перед этим уходят в выборку проверки."""
    if check:
        make_check(folder)
    profiles = load_profiles()
    stats = {"pairs": 0, "graded": 0, "failed": 0, "missing": 0}
    for path in sorted(folder.glob("*.csv")):
        company = profiles[path.stem]
        rows = labels.read_rows(path)
        for row in rows:
            stats["pairs"] += 1
            news = load_news(conn, row["news_id"])
            if news is None:
                stats["missing"] += 1
                continue
            try:
                value, why = grade(client, company, news, week(news.get("published_at") or news["fetched_at"]))
            except LLMUnavailable:
                if stats["graded"] == 0:
                    raise  # сервер модели не отвечает с первой пары
                value, why = None, ""
            if value is None:  # ответ без оценки 0–3: пара остается без оценки, число таких пар выводится
                stats["failed"] += 1
                row["grade"], row["note"] = "", ""
                continue
            row["grade"], row["note"] = str(value), MODEL_NOTE + why
            stats["graded"] += 1
        labels.write_rows(path, rows)
    return stats
