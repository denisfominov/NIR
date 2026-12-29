"""Проверка контекста: касается ли событие новости компании или слова из профиля стоят в ней случайно.

M3 находит слова профиля и не понимает, о чем новость: станок на выставке к юбилею Петра I для него такой же, как станок
в новости о ценах на оборудование. M4 просит модель назвать факты, которые новость упоминает, поэтому ошибается так же.
Здесь модель читает заголовок и начало новости и отвечает одной цифрой, как событие связано с компанией (ступени описаны
в `context_v2.md`). Одна цифра приходит в несколько раз быстрее списка связей с цитатами, поэтому проверить можно не 20
новостей, а 100.

Балл – средняя ступень по вероятностям цифр, а не сама цифра: так различаются новости одной ступени. Он умножается на
балл M3, в котором учтены веса фактов, свежесть и сомнения. Посторонние новости в ленту не попадают.
"""

import json
from datetime import datetime
from pathlib import Path

from backend.company.schema import CompanyProfile
from backend.llm.client import MAX_ERRORS_IN_ROW, LLMUnavailable
from backend.match.links import news_text, profile_facts
from backend.match.score import matcher_for, rank
from backend.news.sources import origin

PROMPT_VERSION = "context_v2"
PROMPT = (Path(__file__).resolve().parents[1] / "llm" / "prompts" / f"{PROMPT_VERSION}.md").read_text(encoding="utf-8")
STEPS = "0123"
CHARS = 300                # заголовок и начало новости. Чтение всей новости порядка не улучшило (`results/whole.md`)
DEPTH = 100                # сколько первых новостей M3 проверяет модель
ALIEN = 0.02               # при меньшем балле событие считается посторонним
NEUTRAL = 1.0              # балл новости, о которой модель не ответила


def messages(company: CompanyProfile, item, prompt: str = PROMPT, text: str = "") -> list[dict]:
    facts = [fact.text for fact in profile_facts(company)]
    if company.competitors:                               # в профилях эксперимента их нет
        facts += [f"конкурент: {name}" for name in matcher_for(company).rivals(item)]
    user = "\n".join([f"Компания: {company.name}", company.description, *facts, "", f"Новость{origin(item)}:",
                      text or news_text(item)[1][:CHARS]])
    return [{"role": "system", "content": prompt}, {"role": "user", "content": user}]


def value(answer: str) -> float:
    """Балл от 0 до 3 по вероятностям цифр."""
    found = json.loads(answer)
    total = sum(found.values())
    return sum(int(step) * share for step, share in found.items()) / total if total else NEUTRAL


def ask(client, company: CompanyProfile, item, prompt: str = PROMPT) -> float:
    return value(client.choose(messages(company, item, prompt), STEPS))


def known(client, company: CompanyProfile, item, prompt: str = PROMPT) -> float | None:
    """Балл из кэша. None, если модель эту новость еще не читала."""
    answer = client.known(messages(company, item, prompt), STEPS)
    return None if answer is None else value(answer)


def read(client, company: CompanyProfile, news: list, step=lambda total: None, ask=ask) -> dict:
    """{новость: ответ на вопрос `ask`}, обычно балл связи. Новость, на которой сервер оборвал ответ, пропускается.
    Несколько ошибок подряд значат, что сервер недоступен. `step` вызывается после каждой новости и получает общее их
    число."""
    found, failed = {}, 0
    for item in news:
        try:
            found[item["id"]] = ask(client, company, item)
            failed = 0
        except LLMUnavailable:
            failed += 1
            if failed >= MAX_ERRORS_IN_ROW:
                raise
        step(len(news))
    return found


class ContextRanker:
    """Первые `depth` новостей M3 без посторонних, по произведению балла M3 и балла связи."""

    def __init__(self, client, depth: int = DEPTH):
        self.client, self.depth = client, depth

    def __call__(self, company: CompanyProfile, items, now: datetime, k: int = 10,
                 step=lambda total: None) -> list[str]:
        by_id, matches = {item["id"]: item for item in items}, rank(company, items, now, k=self.depth)
        found = read(self.client, company, [by_id[match.news_id] for match in matches], step)
        scores = {match.news_id: match.score * found.get(match.news_id, NEUTRAL) for match in matches
                  if found.get(match.news_id, NEUTRAL) >= ALIEN}
        return sorted(scores, key=scores.get, reverse=True)[:k]
