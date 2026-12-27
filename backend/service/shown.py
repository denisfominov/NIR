"""Журнал показов: какие новости пользователь видел, на каком месте они стояли и какие он открыл.

По отметкам видно, что оценили, но не отличить новость, которую пропустили, от той, до которой не долистали. Страница
присылает новости, которые секунду были на экране хотя бы наполовину, и переходы по ссылкам. С местом сохраняются балл,
ответ проверки контекста и `VERSION`, отпечаток файлов, от которых зависит порядок. На ленту журнал не влияет. По нему
можно сравнить места с отметками, а позже проверить новый порядок на прошлых показах.

    uv run python -m backend.service.shown              # сколько новостей видели, открыли и отметили на разных местах
"""

import hashlib
import sqlite3
from collections import Counter
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

from backend.match import context
from backend.service import feedback

ROOT = Path(__file__).resolve().parents[1]
ORDER = ("service/feed.py", "service/meaning.py", "match/score.py", "vocabulary.json",
         f"llm/prompts/{context.PROMPT_VERSION}.md")
VERSION = hashlib.sha256(b"".join((ROOT / name).read_bytes() for name in ORDER)).hexdigest()[:8]
PLACES = (5, 10, 20)       # последние места первых групп в сводке


def save(conn: sqlite3.Connection, company_id: str, method: str, at: datetime, hours: int, news: list[dict]) -> None:
    """Дописывает показы одной ленты. `news` – номер новости, что с ней было (seen или opened), место, балл и ответ
    проверки контекста. Повтор той же записи ничего не меняет."""
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with conn:
        conn.executemany("INSERT OR IGNORE INTO shown VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                         [(company_id, n["id"], n["action"], method, at.isoformat(), hours, n["place"], n["score"],
                           n["context"], VERSION, now) for n in news])


def summary(conn: sqlite3.Connection) -> list[str]:
    """Таблица Markdown по местам ленты. Новость считается один раз, по лучшему месту."""
    grades = {(mark["company_id"], mark["news_id"]): mark["grade"] for mark in feedback.marks(conn)}
    count, groups = Counter(), [f"до {last}" for last in PLACES] + ["дальше"]
    for company, news, place, opened in conn.execute(
            "SELECT company_id, news_id, MIN(place), MAX(action = 'opened') FROM shown WHERE place > 0 "
            "GROUP BY company_id, news_id"):
        group = groups[sum(place > last for last in PLACES)]
        count.update([(group, "seen"), (group, grades.get((company, news))), *[(group, "opened")] * opened])
    fields = ("seen", "opened", *feedback.GRADES)
    return ["| Место | видели | открыли | полезно | средне | неважно |", "|---" * 6 + "|",
            *(f"| {group} | " + " | ".join(str(count[group, field]) for field in fields) + " |" for group in groups)]


if __name__ == "__main__":
    with closing(feedback.connect()) as saved:
        print("\n".join(summary(saved)))
