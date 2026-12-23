import math
from datetime import datetime, timedelta, timezone

import pytest

from backend.company.schema import CompanyProfile
from backend.eval.baselines import DirectChoice, by_freshness, by_name, by_query
from backend.match.bm25 import BM25, by_bm25, content_lemmas, profile_query

NOW = datetime(2026, 12, 14, 12, tzinfo=timezone.utc)


@pytest.fixture(scope="module")
def company():
    return CompanyProfile.model_validate({
        "id": "steel", "name": "Тестсталь", "aliases": ["ТС-Металл"], "size": "large", "okved": "24.10",
        "region": "Вологодская область", "description": "Производитель стального проката",
        "products": [{"value": "горячекатаный прокат", "source": "s", "terms": ["прокат"]}],
        "sources": [{"id": "s", "title": "Отчет", "url": "https://example.org", "accessed": "2026-12-14"}],
    })


def news(id, title, hours_ago=0):
    return {"id": id, "title": title, "summary": "", "body": "",
            "published_at": (NOW - timedelta(hours=hours_ago)).isoformat()}


ITEMS = [
    news("rate", "Банк России сохранил ключевую ставку", hours_ago=1),
    news("steel", "Цены на горячекатаный прокат выросли", hours_ago=5),
    news("name", "Тестсталь открыла новый цех", hours_ago=10),
    news("alias", "Акции ТС-Металл подорожали", hours_ago=3),
    news("future", "Новость из будущего", hours_ago=-2),
]


def test_content_lemmas_drop_service_words():
    assert content_lemmas("Цены на сталь и прокат в Китае") == ["цена", "сталь", "прокат", "китай"]


def test_profile_query_includes_names_facts_and_terms(company):
    query = profile_query(company)
    assert {"тестсталь", "производитель", "горячекатаный", "прокат"} <= set(query)
    assert query.count("прокат") == 3


def test_freshness_ignores_profile_and_future(company):
    assert by_freshness(company, ITEMS, NOW, k=3) == ["rate", "alias", "steel"]


def test_name_baseline_uses_aliases(company):
    assert by_name(company, ITEMS, NOW) == ["alias", "name"]


def test_query_baseline_takes_names_and_profile_phrases_newest_first(company):
    items = ITEMS + [news("future_name", "Тестсталь в будущем", hours_ago=-1)]
    assert by_query(company, items, NOW) == ["alias", "steel", "name"]
    assert by_query(company, items, NOW, k=1) == ["alias"]


def test_direct_choice_takes_known_numbers_in_the_order_of_the_model(company):
    class Client:
        model = "fake"

        def chat(self, messages):
            self.text = messages[-1]["content"]
            return '{"news": [3, "1", 3, 99, 0, "вторая"]}'

    client = Client()
    # кандидаты по id: alias, name, steel. Повтор, чужие номера и слова отбрасываются
    assert DirectChoice(client)(company, ITEMS, NOW) == ["steel", "alias"]
    assert "1. Акции ТС-Металл подорожали" in client.text and "горячекатаный прокат" in client.text
    assert "Новость из будущего" not in client.text


def test_bm25_counted_by_hand():
    index = BM25([["сталь", "цена"], ["ставка"]], k1=1.2, b=0.75)
    idf = math.log(1 + (2 - 1 + 0.5) / (1 + 0.5))
    norm = 1 * 2.2 / (1 + 1.2 * (1 - 0.75 + 0.75 * 2 / 1.5))
    assert index.score(["сталь"], 0) == pytest.approx(idf * norm)
    assert index.score(["сталь"], 1) == 0


def test_bm25_baseline_ranks_matching_news_first(company):
    top = by_bm25(company, ITEMS, NOW)
    assert top[0] == "steel"
    assert set(top) == {"steel", "name", "alias"}
    assert "future" not in top
