"""Проверка контекста: балл по вероятностям цифр, порядок новостей и вопрос к модели."""
import json
from datetime import datetime, timezone

import pytest

from backend.company.schema import CompanyProfile, Fact
from backend.llm.client import LLMUnavailable
from backend.match import context

NOW = datetime(2026, 12, 16, tzinfo=timezone.utc)
COMPANY = CompanyProfile.model_validate({
    "id": "tools", "name": "Тестстанок", "size": "large", "okved": "20.15", "region": "Москва",
    "description": "Продает станки.",
    "products": [{"value": "токарные станки", "source": "s", "terms": ["токарный станок"]}],
    "sources": [{"id": "s", "title": "Отчет", "url": "https://example.org", "accessed": "2026-12-14"}],
})


def news(news_id, title, text=""):
    return {"id": news_id, "title": title, "summary": text, "published_at": "2026-12-15T20:00:00+00:00"}


NEWS = [news("plant", "Завод закупит токарные станки"), news("export", "Экспорт станков вырос", "Токарный станок."),
        news("museum", "Выставка к юбилею царя", "Среди экспонатов токарный станок."), news("sport", "Финал кубка")]


class Model:
    """Отвечает вероятностями цифр: чем закончился бы разбор новости моделью."""
    model = "fake"

    def __init__(self, **steps):
        self.steps, self.asked = steps, []

    def choose(self, messages, options):
        text = messages[1]["content"].split("Новость:\n")[1]
        found = next(item["id"] for item in NEWS if text.startswith(item["title"]))
        self.asked.append(found)
        if self.steps.get(found) is None:
            raise LLMUnavailable("сервер не ответил")
        return json.dumps(self.steps[found])



@pytest.mark.parametrize("answer, score", [
    ({"0": 1.0}, 0.0), ({"0": 0.5, "2": 0.5}, 1.0), ({"2": 0.3, "3": 0.1}, 2.25),
    ({"0": 0.0, "1": 0.0}, context.NEUTRAL)])                  # модель ответила не цифрой
def test_score_is_the_mean_step(answer, score):
    assert context.value(json.dumps(answer)) == pytest.approx(score)


def test_model_reads_profile_and_beginning_of_the_news():
    system, user = context.messages(COMPANY, news("long", "Заголовок", "слово " * 200))
    assert "токарные станки" in user["content"] and "Продает станки." in user["content"]
    assert len(user["content"].split("Новость:\n")[1]) == context.CHARS and "Ответь одной цифрой" in system["content"]


def test_model_knows_where_the_news_comes_from():
    item = {**news("rate", "Совет директоров сохранил ставку"), "source_id": "bbc", "country": "GB"}
    assert "Новость (BBC, Великобритания):\nСовет директоров" in context.messages(COMPANY, item)[1]["content"]


def test_alien_news_leaves_the_feed_and_context_changes_the_order():
    model = Model(plant={"1": 1.0}, export={"3": 1.0}, museum={"0": 1.0})
    assert context.ContextRanker(model)(COMPANY, NEWS, NOW) == ["export", "plant"]
    assert "sport" not in model.asked and len(model.asked) == 3    # новость без слов профиля модель не читает


def test_news_without_an_answer_stays():
    model = Model(plant={"0": 1.0}, export={"2": 1.0}, museum=None)
    assert context.ContextRanker(model)(COMPANY, NEWS, NOW) == ["export", "museum"]
    with pytest.raises(LLMUnavailable):
        context.read(Model(), COMPANY, NEWS)                   # несколько ошибок подряд: сервер недоступен


def test_only_named_competitor_is_shown_to_the_model():
    rivals = [Fact(value=name, source="s", terms=[name]) for name in ("Пумори", "Вебер Комеханикс")]
    company = COMPANY.model_copy(update={"competitors": rivals})
    question = context.messages(company, news("rival", "Пумори открыла завод"))[1]["content"]
    assert "конкурент: Пумори\n" in question and "Комеханикс" not in question
    # в остальных новостях вопрос такой же, как в эксперименте, где конкурентов в профилях нет
    assert context.messages(company, NEWS[0]) == context.messages(COMPANY, NEWS[0])
