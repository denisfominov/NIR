import json

from backend.company.schema import CompanyProfile
from backend.eval import money as experiment
from backend.match import context, money

COMPANY = CompanyProfile.model_validate({
    "id": "steel", "name": "Сталь", "size": "large", "okved": "24.10", "region": "Москва",
    "products": [{"value": "прокат", "source": "s", "terms": ["прокат"]}],
    "sources": [{"id": "s", "title": "Отчет", "url": "https://example.org", "accessed": "2026-12-14"}]})
NEWS = {"id": "n", "title": "Введены пошлины на прокат", "summary": "", "body": "", "source": "TASS"}


class Answering:
    def choose(self, messages, options):
        self.asked = messages
        return json.dumps({"2": 0.5, "3": 0.5})


def test_question_about_money_differs_only_by_the_prompt():
    client = Answering()
    assert money.ask(client, COMPANY, NEWS) == 2.5
    system, user = client.asked
    assert system["content"] == money.PROMPT != context.PROMPT
    assert user == context.messages(COMPANY, NEWS)[1]     # профиль и новость те же, новость в конце


def test_effect_moves_news_only_among_the_first():
    ordered, scores = ["a", "b", "c", "d"], {"a": 4.0, "b": 3.0, "c": 2.0, "d": 1.0}
    effect = {"a": 0.5, "b": 1.0, "d": 3.0}
    # у третьей ответа нет, она остается с прежним баллом, четвертая вне первых трех и не поднимается
    assert money.reorder(ordered, scores, effect, 3) == ["b", "a", "c", "d"]


def test_unrelated_news_get_no_question():
    known = {"first": {"steel": ["a", "b", "c"]}, "base": {"steel": {"a": 3.0, "b": 2.0, "c": 1.0}},
             "scores": {"steel": {"a": 0.0, "b": 1.0, "c": 3.0}}}
    news = [{"id": name, "score": 1.0, "market": False, "title": name, "why": [], "level": "business"} for name in "ac"]
    page = (news, [], ["a", "c"], {"a": 0.0, "c": 3.0})
    assert experiment.questions(known, {"steel": {"c": 3.0}}, {"steel": page}, "steel") == (["c", "b"], [], ["c"])
    assert experiment.page(page, {"c": 2.0}) == (["c"], ["c"])


def test_first_news_wait_for_the_answers_about_money():
    news = [{"id": name, "score": score, "market": False, "title": name, "why": [], "level": "business"}
            for name, score in (("a", 4.0), ("b", 3.0), ("c", 2.0), ("d", 1.0))]
    page = (news, [], ["a", "b", "c", "d"], dict.fromkeys("abcd", 2.0))
    # раньше хватало одного ответа: балл a равен 4 * 2, у непроверенной b он не выше 3 * 2. Теперь нужны три ответа о
    # связи и ответы об эффекте a и b: у оставшейся c балл не выше 2 * 2 * 2, столько же у a
    assert experiment.waiting(page, {"a": 1.0, "b": 1.0, "c": 1.0}, 3, 1) == (1, 5)
    assert experiment.waiting(page, {"a": 3.0, "b": 1.0, "c": 1.0}, 3, 1) == (1, 4)      # 4 * 2 * 3 больше 3 * 2 * 2
