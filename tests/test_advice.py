"""Советы модели: что принимается, а что отбрасывается, и подсчет оценок человека."""
import json
from types import SimpleNamespace

import pytest

from backend.eval import advice, report
from tests.test_match_impact import COMPANY, GAIN, NEWS


class Adviser:
    """Модель, которая сначала разбирает новость, а потом советует. Запоминает разговоры."""
    def __init__(self, *steps, strength=2):
        self.steps, self.strength, self.talks = steps, strength, []

    def chat(self, messages):
        self.talks.append(messages)
        return json.dumps({"do": [*self.steps]} if len(messages) > 2 else {"strength": self.strength, "gain": GAIN})


def test_advice_is_asked_in_the_same_talk():
    step = {"for": "gain", "what": "Предложить заводу договор о установке токарных станков"}
    model = Adviser(step)
    found, steps = advice.propose(model, COMPANY, NEWS)
    assert found["kind"] == "opportunity"
    assert steps == [{"side": "gain", "what": "Предложить заводу договор об установке токарных станков"}]
    first, second = model.talks
    assert second[:2] == first and [one["role"] for one in second[2:]] == ["assistant", "user"]
    assert f"- gain (возможность): {GAIN['how']}" in second[3]["content"] and "{found}" not in second[3]["content"]
    quiet = Adviser(step, strength=0)
    assert advice.propose(quiet, COMPANY, NEWS)[1] == [] and len(quiet.talks) == 1      # второй вопрос не задается


@pytest.mark.parametrize("change", [
    {"for": "loss"},                                                 # такого вывода в разборе нет
    {"what": "Увеличить продажи токарных станков заводу"},           # это цель, а не действие
    {"what": "Предложить покупателям новые условия"},                # ни слова из новости и профиля
    {"what": "Предложить заводу токарные станки со скидкой 15%"}])   # такого числа нет
def test_general_advice_is_dropped(change):
    step = {"for": "gain", "what": "Предложить заводу токарные станки"} | change
    assert advice.propose(Adviser(step), COMPANY, NEWS)[1] == []


def test_advice_on_important_news_is_listed(monkeypatch, tmp_path):
    monkeypatch.setattr(report, "RESULTS", tmp_path)
    monkeypatch.setattr(advice, "choose", lambda: [("magnit", "a", 2), ("lenta", "b", 1)])
    monkeypatch.setattr(advice.judge, "load_news",
                        lambda conn, news: {"id": news, "title": "Подорожал сахар | прогноз"})
    study = {"strength": 2, "loss": {"fact": "p1", "how": "Затраты вырастут", "quote": "Подорожал сахар"}}
    answers = iter([study, {"do": [{"for": "loss", "what": "Закупить сахар до роста, пока сахар подорожал"}]}])
    text = advice.ask(SimpleNamespace(chat=lambda messages: json.dumps(next(answers), ensure_ascii=False)), None)
    assert "найдены у 1, совет дан у 1." in text
    assert "| Магнит | Подорожал сахар / прогноз | риск | Закупить сахар до роста, пока сахар подорожал |" in text
    assert (tmp_path / "steps.md").read_text(encoding="utf-8") == text


@pytest.mark.parametrize("wrong, verdict", [(1, "выполнено"), (2, "не выполнено")])
def test_condition_is_checked_on_human_grades(monkeypatch, tmp_path, wrong, verdict):
    rows = ["good"] * (4 - wrong) + ["wrong"] * wrong
    monkeypatch.setattr(report, "RESULTS", tmp_path)
    monkeypatch.setattr(advice, "LABELS", tmp_path / "advice.csv")
    (tmp_path / "advice.csv").write_text("company,news_id,what,effect,advice\n" + "".join(
        f"c{n},{n},Предложить,yes,{grade}\n" for n, grade in enumerate(rows)), encoding="utf-8")
    text = advice.by_human()
    assert f"Условие {verdict}." in text
    assert "| риск или возможность названы верно | 4 из 4 | 100% (100%–100%) |" in text
