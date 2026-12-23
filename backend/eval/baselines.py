"""Бейзлайны для сравнения с методом по профилю.

- M0 `by_freshness` – самые свежие новости, профиль не используется. Нижняя граница.
- `by_name` – новости, где компания названа, самые свежие сверху. Так работают оповещения по упоминаниям.
- `by_query` – запрос мониторинга: новости, где есть название компании или фраза из ее продуктов, сырья, рынков,
  покупателей и поставщиков, самые свежие сверху. Так аналитик настраивает запрос в системе мониторинга СМИ:
  список ключевых слов через ИЛИ, выдача по дате.
- `DirectChoice` – языковая модель сама выбирает десять новостей из списка, как если бы ее спросили об этом в чате.

Еще два бейзлайна, M1 (BM25) и M2 (векторы), лежат в `backend/match`: ими пользуются M4, M5 и сервис. У всех методов
один вход (компания, новости, момент «сейчас», k) и один выход – id новостей по порядку.
"""

from datetime import datetime
from pathlib import Path

from backend.company.schema import CompanyProfile
from backend.llm.client import parse_json
from backend.match.links import DEPTH, LinkRanker, profile_facts
from backend.match.score import matcher_for
from backend.match.tags import news_text, published

CHOICE_PROMPT = Path(__file__).resolve().parents[1] / "llm" / "prompts" / "choose_v1.md"
CHOICE_CHARS = 120      # заголовок и начало анонса: полсотни новостей с профилем помещаются в один запрос


def _newest_first(items):
    return sorted(items, key=lambda item: (published(item), item["id"]), reverse=True)


def by_freshness(company: CompanyProfile, items, now: datetime, k: int = 10) -> list[str]:
    return [item["id"] for item in _newest_first(items) if published(item) <= now.isoformat()][:k]


def by_name(company: CompanyProfile, items, now: datetime, k: int = 10) -> list[str]:
    names = matcher_for(company).names
    return [item["id"] for item in _newest_first(items)
            if published(item) <= now.isoformat() and names.find(news_text(item))][:k]


def by_query(company: CompanyProfile, items, now: datetime, k: int = 10) -> list[str]:
    matcher = matcher_for(company)
    found = []
    for item in _newest_first(items):
        if published(item) > now.isoformat():
            continue
        text = news_text(item)
        if matcher.names.find(text) or matcher.terms.find(text):
            found.append(item["id"])
            if len(found) == k:
                break
    return found


class DirectChoice:
    """Модель получает тот же профиль и тех же кандидатов, что M4, но сама решает, что важно: возвращает номера десяти
    новостей. Связи с профилем она не называет, и проверить ее выбор нечем. Кандидаты идут в порядке id, то есть в
    случайном: иначе модель могла бы повторить порядок M3."""

    def __init__(self, client, depth: int = DEPTH):
        self.client = client
        self.candidates = LinkRanker(client, depth=depth).candidates

    def __call__(self, company: CompanyProfile, items, now: datetime, k: int = 10) -> list[str]:
        found = sorted(self.candidates(company, items, now), key=lambda item: item["id"])
        facts = "\n".join(fact.text for fact in profile_facts(company))
        news = "\n".join(f"{number}. {_headline(item)}" for number, item in enumerate(found, 1))
        user = f"Компания: {company.name}\n{company.description}\n\nФакты профиля:\n{facts}\n\nНовости:\n{news}"
        answer = parse_json(self.client.chat([{"role": "system", "content": CHOICE_PROMPT.read_text(encoding="utf-8")},
                                              {"role": "user", "content": user}]))
        numbers = answer.get("news") if isinstance(answer.get("news"), list) else []
        chosen = dict.fromkeys(int(number) for number in numbers if str(number).isdigit())
        return [found[number - 1]["id"] for number in chosen if 0 < number <= len(found)][:k]


def _headline(item) -> str:
    title = item["title"]
    return title if len(title) >= CHOICE_CHARS else " ".join(f"{title}. {item['summary']}".split())[:CHOICE_CHARS]
