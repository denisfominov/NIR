"""Что новость означает для компании: риск, возможность или фон, с пояснением и советом аналитику.

Это функция сервиса, а не метод ранжирования: порядок ленты от нее не зависит, и nDCG ее не измеряет. Модель
вызывается только по запросу пользователя для одной новости. Вывод должен опираться на цитату из новости, она
проверяется так же, как в M4 (`backend/match/quotes.py`). Если цитаты в тексте нет, пояснение не показывается.
"""

from pathlib import Path

from backend.company.schema import CompanyProfile
from backend.llm.client import parse_json
from backend.match.links import news_text, profile_facts
from backend.match.quotes import contains, in_form, normalize

PROMPT_VERSION = "impact_v1"
PROMPT = Path(__file__).resolve().parents[1] / "llm" / "prompts" / f"{PROMPT_VERSION}.md"
KINDS = {"risk", "opportunity", "info"}


def messages(company: CompanyProfile, item) -> list[dict]:
    facts = "\n".join(fact.text for fact in profile_facts(company))
    _, text = news_text(item)
    user = f"Компания: {company.name}\n{company.description}\n{facts}\n\nНовость:\n{text}"
    return [{"role": "system", "content": PROMPT.read_text(encoding="utf-8")}, {"role": "user", "content": user}]


def assess(client, company: CompanyProfile, item) -> dict:
    """{"kind", "effect", "quote", "action"} или {"error": причина}, если ответ не прошел проверку."""
    answer = parse_json(client.chat(messages(company, item)))
    kind = str(answer.get("kind", "")).strip()
    effect = str(answer.get("effect", "")).strip()
    quote = str(answer.get("quote", "")).strip(" .,;:\"«»")
    if kind not in KINDS or not effect:
        return {"error": "неполный ответ модели"}
    text = news_text(item)[1]
    if not contains(normalize(text), normalize(quote)):
        quote = in_form(text, quote)                      # те же слова в другой форме: берется фрагмент новости
    if not quote:
        return {"error": "вывод модели не подтверждается цитатой из новости"}
    action = str(answer.get("action", "")).strip() if kind != "info" else ""
    return {"kind": kind, "effect": effect, "quote": quote, "action": action}
