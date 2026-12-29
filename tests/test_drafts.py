"""Проверки автоматического профиля и оценки последствий: сбор черновика, таблицы, выбор пар."""

import json
from types import SimpleNamespace

import pytest

from backend.company.load import load_profiles
from backend.eval import drafts, impact, report
from backend.eval.metrics import RELEVANT_FROM
from backend.llm.client import LLMUnavailable

GUESS = {"value": "подшипники", "source": "industry", "terms": ["подшипники"]}
KNOWN = {"value": "Станки", "source": "wiki", "terms": ["станки"]}


def test_confirmed_guess_is_replaced_and_others_stay():
    """Как в форме: найденное раньше остается, догадка, которую подтвердил текст, заменяется, прочие остаются."""
    steel = {"value": "сталь", "source": "industry", "terms": ["сталь"]}
    found = {"products": [KNOWN], "inputs": [GUESS, steel], "sources": [{"id": "wiki"}]}
    drill = {"value": "сверла", "source": "site", "terms": ["сверла"]}
    bearing = {**GUESS, "source": "site"}
    merged = drafts.with_read(found, {"facts": {"products": [drill], "inputs": [bearing]}, "countries": ["Китай"],
                                      "operating_regions": [], "sources": [{"id": "site"}]})
    assert merged["products"] == [KNOWN, drill] and merged["inputs"] == [bearing, steel]
    assert [source["id"] for source in merged["sources"]] == ["wiki", "site"] and merged["countries"] == ["Китай"]


def test_draft_feed_is_scored_with_new_grades(monkeypatch, tmp_path):
    monkeypatch.setattr(report, "RESULTS", tmp_path)
    draft = {"magnit": {
        "id": "inn-1", "name": "Магнит", "okved": "47.11",
        "sources": [{"id": "wiki", "title": "Википедия", "accessed": "2026-12-24"}],
        "products": [{"value": "доставка продуктов", "source": "wiki", "terms": ["доставка продуктов"]}]}}
    data = {"tops": {drafts.CHECKED: {"magnit": ["a", "b"]}, drafts.QUICK: {"magnit": ["c", "a"]},
                     drafts.READ: {"magnit": ["a", "b"]}},
            "grades": {"magnit": {}}, "profiles": {drafts.QUICK: draft, drafts.READ: draft}}
    text = drafts.write(data, {"magnit": {"a": 3, "b": 1}}, {"magnit": ["b", "a"]})
    assert "при тех же оценках: 0.7" in text and "С чтением против черновика: +0." in text
    assert "| черновик | 1 | 0.5" in text and "| 1 | 50% | 1.0 |" in text and "без оценки судьи: 1" in text


def test_every_fact_of_a_profile_covers_itself():
    company = load_profiles()["magnit"]
    assert drafts.covered(company, company) == sum(len(getattr(company, group)) for group in drafts.FACT_GROUPS)


def test_broken_answers_of_the_judge_leave_pairs_ungraded(monkeypatch):
    """Судья иногда зацикливается на одной новости. Если обрывается каждый ответ, дело в сервере."""
    def broken(client, company, news, week):
        if broken.always or news["id"] == "a":
            raise LLMUnavailable("ответ оборван")
        return 2, ""
    monkeypatch.setattr(drafts, "make_client", lambda **settings: None)
    monkeypatch.setattr(drafts.judge, "load_news", lambda conn, news: {"id": news, "published_at": "2026-12-15"})
    monkeypatch.setattr(drafts.judge, "grade", broken)
    broken.always = False
    assert drafts.assess({"черновик": {"magnit": ["a", "b"]}}, {"magnit": {}}, {}) == {"magnit": {"b": 2}}
    broken.always = True
    with pytest.raises(LLMUnavailable):
        drafts.assess({"черновик": {"magnit": [str(n) for n in range(30)]}}, {"magnit": {}}, {})


def test_sample_has_all_important_pairs_and_no_important_among_the_rest():
    pairs = impact.choose()
    important = [pair for pair in pairs if pair[2] >= RELEVANT_FROM]
    assert len(important) == 52 and len(pairs) == 52 + impact.UNIMPORTANT and len(set(pairs)) == len(pairs)


def test_chosen_sphere_adds_its_facts_and_keeps_the_found():
    known = [{"value": "электроэнергия", "source": "wiki", "terms": ["электроэнергия"]}]
    found = drafts.with_sphere({"name": "Станция", "okved": "", "topics": [], "products": known, "inputs": []}, "35.11")
    assert found["okved"] == "35.11" and found["products"] == known
    assert found["topics"] and found["inputs"][0]["source"] == "industry"


def test_answer_is_kept_for_every_pair(monkeypatch):
    """Настоящие профили, новость и модель подставные. Вывод без цитаты из новости влиянием не считается."""
    monkeypatch.setattr(impact.judge, "load_news", lambda conn, news: {"id": news, "title": "Подорожал сахар"})
    answer = '{"strength": 2, "loss": {"fact": "p1", "how": "Затраты вырастут", "quote": "Подорожал сахар"}}'
    answers = iter([answer, answer.replace("ал сахар", "ала мука")])
    model = SimpleNamespace(chat=lambda messages: next(answers))
    found = impact.assess([("magnit", "a"), ("lenta", "b")], model, None)
    assert found == {("magnit", "a"): ("risk", 2), ("lenta", "b"): ("none", 0)}


def test_steps_of_important_news_are_listed(monkeypatch, tmp_path):
    monkeypatch.setattr(report, "RESULTS", tmp_path)
    monkeypatch.setattr(impact, "choose", lambda: [("magnit", "a", 2), ("lenta", "b", 1)])
    monkeypatch.setattr(impact.judge, "load_news",
                        lambda conn, news: {"id": news, "title": "Подорожал сахар | прогноз"})
    study = {"strength": 2, "loss": {"fact": "p1", "how": "Затраты вырастут", "quote": "Подорожал сахар"}}
    answers = iter([study, {"do": [{"for": "loss", "what": "Закупить сахар до роста, пока сахар подорожал"}]}])
    text = impact.steps(SimpleNamespace(chat=lambda messages: json.dumps(next(answers), ensure_ascii=False)), None)
    assert "найдены у 1, действие показано у 1." in text
    assert "| Магнит | Подорожал сахар / прогноз | риск | Закупить сахар до роста, пока сахар подорожал |" in text
    assert (tmp_path / "steps.md").read_text(encoding="utf-8") == text


@pytest.mark.parametrize("answers, expected", [([], 0), ([("risk", 2), ("none", 0)], 0.5), ([("both", 1)], 0)])
def test_only_noticeable_influence_counts(answers, expected):
    assert impact.share(answers) == expected
