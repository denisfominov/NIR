"""Финансовый эффект: изменит ли событие выручку или затраты компании и насколько.

Проверка контекста (`backend/match/context.py`) отвечает, касается ли новость компании. Здесь о первых новостях
проверенной ленты модель отвечает на второй короткий вопрос, ступенью от 0 до 3 (`money_v1.md`), и балл новости
умножается на средний ответ. Ступень – мнение модели о силе события, это не сумма и не вероятность.

В сервис порядок не вошел: в слепом сравнении человек предпочел прежний (`data/labels/README.md`, 25.12.2026).
"""

from pathlib import Path

from backend.company.schema import CompanyProfile
from backend.match import context

PROMPT_VERSION = "money_v1"
PROMPT = (Path(__file__).resolve().parents[1] / "llm" / "prompts" / f"{PROMPT_VERSION}.md").read_text(encoding="utf-8")
FIRST = 30                 # о скольких первых новостях проверенной ленты спрашивать


def ask(client, company: CompanyProfile, item) -> float:
    return context.ask(client, company, item, PROMPT)


def known(client, company: CompanyProfile, item) -> float | None:
    """Ступень из кэша. None, если модель на этот вопрос еще не отвечала."""
    return context.known(client, company, item, PROMPT)


def reorder(ordered: list[str], scores: dict[str, float], effect: dict[str, float], count: int = FIRST) -> list[str]:
    """Первые `count` новостей из `ordered` по произведению балла и эффекта, остальные ниже в прежнем порядке."""
    first = sorted(ordered[:count], key=lambda i: scores[i] * effect.get(i, context.NEUTRAL), reverse=True)
    return first + ordered[count:]
