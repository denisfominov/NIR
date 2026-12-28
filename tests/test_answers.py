"""Проверка ответов на вопросы: какие новости берутся, что считается верным ответом и что попадает в таблицу."""
import json
from datetime import UTC, datetime

from backend.company.load import load_profiles
from backend.eval import answers
from backend.llm.client import LLMUnavailable

LIMIT = "Торговым сетям могут ввести лимит в 20% на продажу собственных товаров"


class Says:
    """Модель, которая всегда отвечает одно и то же и помнит, о чем ее просили."""
    def __init__(self, **reply):
        self.reply, self.asked = json.dumps(reply, ensure_ascii=False), []

    def chat(self, messages, options=""):
        self.asked.append(messages[0]["content"])
        return self.reply


def news(news_id: str, title: str) -> dict:
    return {"id": news_id, "title": title, "summary": "", "body": "", "url": "https://rbc.ru/1", "source": "РБК",
            "source_id": "rbc", "published_at": "2026-12-17T10:00:00+00:00", "fetched_at": "2026-12-17T10:00:00+00:00"}


def test_only_titles_with_one_amount_are_taken_and_each_once():
    titles = {"a": LIMIT, "b": "Торговые сети открыли 15 магазинов", "c": "Торговые сети: рост на 5% и 7%",
              "d": "Торговые сети закрыли магазины", "e": "Лимит в 20% введут для торговых сетей"}
    profiles = {key: load_profiles()[key] for key in ("magnit", "lenta")}
    found = answers.chosen(profiles, [news(*pair) for pair in titles.items()], datetime(2026, 12, 18, tzinfo=UTC))
    assert [(one["company"], one["news"]) for one in found] == [("magnit", "a"), ("lenta", "e")]
    assert {one["value"] for one in found} == {"20"}


def test_question_must_not_name_the_number():
    one = {"title": LIMIT, "value": "20", "date": "2026-12-20"}
    good = "Какой лимит на продажу собственных товаров могут ввести торговым сетям 20 декабря?"
    judge = Says(question=good)
    assert answers.question(judge, one) == good and judge.asked[0].startswith("По заголовку новости составь")
    assert answers.question(Says(question="Введут ли сетям лимит в 20%?"), one) == ""
    assert answers.question(Says(question="Лимит для сетей"), one) == ""
    assert answers.question(Says(question="Какой percentage продаж ограничат сетям?"), one) == ""


def test_question_in_other_words_must_differ():
    text, other = "Какой лимит введут торговым сетям?", "Какое ограничение ждет ритейлеров?"
    judge = Says(question=other)
    assert answers.rephrased(judge, text) == other and judge.asked[0].startswith("Перепиши вопрос другими словами")
    assert answers.rephrased(Says(question=text), text) == answers.rephrased(Says(question="Лимит"), text) == ""


def test_outcome_ignores_dates_and_numbers_of_the_question():
    def result(text):
        return answers.outcome([{"text": text}], "20", "Какой лимит введут в 2027 году для 5 сетей?")
    assert result("Лимит составит 20%, решение 16 декабря") == answers.RIGHT
    assert result("Лимит составит 30%") == answers.OTHER
    assert result("Решение по 5 сетям примут 20 декабря 2026 года") == answers.VAGUE
    assert answers.outcome([], "20", "Какой лимит?") == answers.NOTHING
    assert answers.outcome([{"text": "Лимит – 20%"}], "20", "Какой лимит введут 20 декабря?") == answers.RIGHT


def test_table_counts_wanted_answers_and_lists_the_rest():
    said = {"read": ["a"], "points": [{"text": "Лимит составит 20%"}]}
    asked = [{"company": "magnit", "news": "a", "title": LIMIT, "value": "20", "question": "Какой лимит?",
              "found": {answers.SERVICE: ["b", "a"], answers.WORDS: ["b"]},
              answers.WITH: said, answers.WITHOUT: {"read": ["b"], "points": [{"text": "Лимит составит 30%"}]}},
             {"company": "lenta", "news": "c", "title": "", "value": "7", "question": ""}]
    text = answers.table(asked)
    assert "Подходящих новостей 2, вопросов по ним 1, компаний 1" in text and "сервис отобрал в 1 случаях" in text
    assert f"другими словами (1): {answers.SERVICE} – в 1, {answers.WORDS} – в 0." in text
    assert f"| {answers.WITH} | 1 | 0 | 0 | 0 | 100%" in text and f"| {answers.WITHOUT} | 0 | 1 | 0 | 0 | 0%" in text
    assert "- Какой лимит? Ожидалось 20, другое число: Лимит составит 30%" in text


def test_second_answer_does_not_see_news_with_the_number(monkeypatch):
    items = [news("a", LIMIT), news("b", "Торговые сети открыли новые магазины")]
    monkeypatch.setattr(answers, "load_set", lambda path: (items, None, datetime(2026, 12, 18, tzinfo=UTC)))
    points = [{"text": "Лимит составит 20%", "news": 1, "quote": "лимит в 20%"}]
    monkeypatch.setattr(answers, "make_client", lambda model="": Says(
        question="Какой лимит введут торговым сетям?", points=points))
    one = answers.run([])[0]
    assert set(one[answers.WITH]["read"]) == {"a", "b"} and one[answers.WITHOUT]["read"] == ["b"]
    assert one[answers.WITHOUT]["points"] == []                          # такой цитаты в новости «b» нет
    assert one["other"] == "" and "found" not in one                     # модель вернула вопрос без изменений


def test_aborted_reply_skips_the_question(monkeypatch):
    class Breaks(Says):
        def chat(self, messages, options=""):
            raise LLMUnavailable("ответ оборван")
    end = datetime(2026, 12, 18, tzinfo=UTC)
    monkeypatch.setattr(answers, "load_set", lambda path: ([news("a", LIMIT)], None, end))
    monkeypatch.setattr(answers, "make_client", lambda model="": Breaks())
    assert [one["question"] for one in answers.run([])] == [""]
