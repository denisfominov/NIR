"""Готовые значения для формы профиля, которых нет в справочнике отраслей (`backend/company/catalog.json`).

Они накапливаются сами: новый продукт, сырье, рынок, покупатель или поставщик запоминается, когда пользователь сохраняет
профиль, и дальше предлагается в списке при заполнении любой компании. Черновик, который не сохранили, списков не
меняет: его никто не проверил. Хранятся значения рядом с отметками пользователя, в `feedback.db`. Убранное
пользователем значение остается в таблице пустым, чтобы следующий профиль его не вернул.
"""

import json
import re
from contextlib import closing
from datetime import datetime, timezone

from backend.company import catalog
from backend.company.schema import FACT_GROUPS
from backend.match.text import lemmas, morph
from backend.service import feedback

LONGEST = 60               # знаков: более длинное – описание, а не значение для списка
OWN = re.compile(r"[\d«(]")   # числа, кавычки и пояснения в скобках: сведение об одной компании, другим оно не нужно
SHORT = {"сельхоз": "сельскохозяйственный", "строй": "строительный", "спец": "специальный", "мед": "медицинский",
         "гос": "государственный", "пром": "промышленный", "электро": "электрический"}


def _full(word: str) -> list[str]:
    """«Сельхозтехника» – «сельскохозяйственный» и «техника». Остаток должен быть словом, иначе это не сокращение."""
    for short, full in SHORT.items():
        rest = word.removeprefix(short)
        if rest != word and len(rest) > 4 and morph().word_is_known(rest):
            return [full, *lemmas(rest)]
    return [word]


def key_of(value: str) -> str:
    """Одинаковый у разных форм, сокращений и порядка слов: «Подшипники» и «подшипник», «стройматериалы» и
    «материалы строительные». Слова с близким смыслом («резак» и «резец») остаются разными значениями."""
    return " ".join(sorted(part for word in lemmas(value) for part in _full(word)))


def known(group: str) -> set[str]:
    """Ключи значений группы, которые есть в справочнике."""
    facts = catalog.markets() if group == "markets" else \
        [fact for key in catalog.load()["fields"] for fact in catalog.options(key).get(group, [])]
    return {key_of(fact["value"]) for fact in facts}


def remember(facts: dict[str, list[dict]]) -> None:
    """Добавляет значения, которых в списках еще нет."""
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    rows = []
    for group in FACT_GROUPS:
        old = known(group) if facts.get(group) else set()
        rows += [(group, key_of(fact["value"]), fact["value"], json.dumps(fact["terms"], ensure_ascii=False), now)
                 for fact in facts.get(group, [])
                 if len(fact["value"]) <= LONGEST and key_of(fact["value"]) and key_of(fact["value"]) not in old]
    with closing(feedback.connect()) as conn, conn:
        conn.executemany("INSERT OR IGNORE INTO ready_values VALUES (?, ?, ?, ?, ?)", rows)


def added() -> dict[str, list[dict]]:
    """Накопленные значения по группам профиля, без сведений об одной компании."""
    found = {group: [] for group in FACT_GROUPS}
    with closing(feedback.connect()) as conn:
        for row in conn.execute("SELECT * FROM ready_values WHERE value <> ''"):
            if not OWN.search(row["value"]):
                found[row["part"]].append({"value": row["value"], "source": catalog.SOURCE,
                                           "terms": json.loads(row["terms"])})
    return found


def forget(group: str, value: str) -> None:
    """Убирает накопленное значение из списков. В профилях, где оно уже есть, оно остается."""
    with closing(feedback.connect()) as conn, conn:
        conn.execute("UPDATE ready_values SET value = '' WHERE part = ? AND value = ?", (group, value))
