"""Ответ на вопрос пользователя по найденным новостям.

Модель получает несколько новостей с номерами и отвечает только по ним. Каждое утверждение она привязывает к одной
новости и к цитате из нее. Код принимает утверждение, если новость с таким номером есть, цитата в ней есть, а в самом
утверждении нет чисел, которых нет в этой новости. Дату выхода новости модель видит рядом с номером и может назвать.
Если не принято ни одно утверждение, сервис пишет, что ответа в новостях нет.
"""

import re
from pathlib import Path

from backend.company.schema import CompanyProfile
from backend.llm.client import parse_json
from backend.match.links import news_text
from backend.match.quotes import confirmed, numbers, tidy
from backend.match.text import inside
from backend.news.sources import origin

PROMPT_VERSION = "ask_v1"
PROMPT = (Path(__file__).resolve().parents[1] / "llm" / "prompts" / f"{PROMPT_VERSION}.md").read_text(encoding="utf-8")
NEWS = 8                   # по скольким новостям отвечает модель: вместе с ответом они помещаются в ее контекст
CHARS = 700                # начало каждой новости
MOST = 4                   # утверждений в ответе
MONTHS = "января февраля марта апреля мая июня июля августа сентября октября ноября декабря".split()


def _text(item) -> str:
    return news_text(item)[1][:CHARS]


def _undated(text: str, item) -> str:
    """Утверждение без даты выхода новости: этих чисел в самом тексте может не быть."""
    year, month, day = map(int, item["published_at"][:10].split("-"))
    return re.sub(rf"\b{day} {MONTHS[month - 1]}( {year})?", "", text)


def messages(company: CompanyProfile, question: str, items) -> list[dict]:
    news = "\n\n".join(f"[{n}] {item['published_at'][:10]}{origin(item)}. {_text(item)}"
                       for n, item in enumerate(items, 1))
    user = f"Компания: {company.name}\n{company.description}\n\nНовости:\n{news}\n\nВопрос: {question}"
    return [{"role": "system", "content": PROMPT}, {"role": "user", "content": user}]


def answer(client, company: CompanyProfile, question: str, items) -> dict:
    return checked(client.chat(messages(company, question, items)), question, items)


def checked(reply: str, question: str, items) -> dict:
    """Утверждения с подтвержденной ссылкой: `points` – текст, id новости и цитата, `missing` – чего в новостях не
    хватило, `dropped` – сколько утверждений отброшено."""
    raw, points = parse_json(reply), []
    listed = raw.get("points") if isinstance(raw.get("points"), list) else []
    for point in listed[:MOST]:
        number = point.get("news") if isinstance(point, dict) else None
        if not isinstance(number, int) or not 1 <= number <= len(items):
            continue
        item, text = items[number - 1], tidy(point.get("text"))
        quote = confirmed(_text(item), tidy(point.get("quote")))
        if text and quote and numbers(_undated(text, item)) <= numbers(f"{_text(item)} {question}"):
            points.append({"text": text, "news": item["id"], "quote": quote})
    return {"points": points, "missing": inside(tidy(raw.get("missing"))), "dropped": len(listed[:MOST]) - len(points)}
