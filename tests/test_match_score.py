from datetime import datetime, timedelta, timezone

import pytest

from backend.company.schema import CompanyProfile
from backend.match.score import Weights, freshness, matcher_for, rank, score

NOW = datetime(2026, 12, 14, 12, tzinfo=timezone.utc)


@pytest.fixture(scope="module")
def company():
    return CompanyProfile.model_validate({
        "id": "fertilizers",
        "name": "Тестовые удобрения",
        "aliases": ["ТУ-Агро"],
        "size": "large",
        "okved": "20.15",
        "region": "Мурманская область",
        "countries": ["ИНДИЯ"],
        "products": [{"value": "фосфорные удобрения", "source": "s", "terms": ["фосфорные удобрения", "NPK"]}],
        "topics": [{"key": "fx", "reason": "экспортер", "source": "s"}],
        "sources": [{"id": "s", "title": "Отчет", "url": "https://example.org", "accessed": "2026-12-14"}],
    })


def news(id, title, body="", hours_ago=0):
    published = (NOW - timedelta(hours=hours_ago)).isoformat()
    return {"id": id, "title": title, "summary": "", "body": body, "published_at": published}


def kinds(match):
    return {e.kind for e in match.evidence}


def test_each_kind_of_evidence(company):
    matcher = matcher_for(company)
    assert kinds(score(matcher, news("a", "ТУ-Агро отчиталась за год"), NOW)) == {"name"}
    assert kinds(score(matcher, news("b", "Спрос на NPK вырос"), NOW)) == {"term"}
    assert kinds(score(matcher, news("c", "Курс рубля укрепился"), NOW)) == {"topic"}
    assert "industry" in kinds(score(matcher, news("d", "Химическая промышленность нарастила выпуск"), NOW))


def test_weights_add_up_and_title_counts_more(company):
    matcher = matcher_for(company)
    weights = Weights(half_life_hours=None)
    in_title = score(matcher, news("a", "ТУ-Агро снизила цены на фосфорные удобрения"), NOW, weights)
    assert in_title.score == pytest.approx((3.0 + 2.0) * 1.5)
    in_body = score(matcher, news("b", "Новости рынка", body="ТУ-Агро снизила цены"), NOW, weights)
    assert in_body.score == pytest.approx(3.0)


def test_kind_counted_once(company):
    matcher = matcher_for(company)
    item = news("a", "Цены на NPK", body="фосфорные удобрения и снова NPK")
    once = score(matcher, item, NOW, Weights(half_life_hours=None))
    assert once.score == pytest.approx(2.0 * 1.5)


def test_geography_alone_does_not_select_news(company):
    matcher = matcher_for(company)
    assert score(matcher, news("a", "В Индии прошли выборы"), NOW).score == 0
    together = score(matcher, news("b", "Индия закупит фосфорные удобрения"), NOW, Weights(half_life_hours=None))
    assert together.score == pytest.approx((2.0 + 0.5) * 1.5)


def test_freshness_halves_score_every_half_life():
    published = (NOW - timedelta(hours=48)).isoformat()
    assert freshness(published, NOW, 48) == pytest.approx(0.5)
    assert freshness(published, NOW, None) == 1.0
    assert freshness(None, NOW, 48) == 1.0
    future = (NOW + timedelta(hours=5)).isoformat()
    assert freshness(future, NOW, 48) == 1.0


def test_ablation_switches_off_one_kind(company):
    matcher = matcher_for(company)
    item = news("a", "ТУ-Агро снизила цены на фосфорные удобрения")
    without_name = score(matcher, item, NOW, Weights().without("name").without("freshness"))
    assert without_name.score == pytest.approx(2.0 * 1.5)
    assert Weights().without("title").title_bonus == 1.0


def test_rank_orders_by_score_then_freshness(company):
    items = [
        news("old-name", "ТУ-Агро открыла склад", hours_ago=96),
        news("new-name", "ТУ-Агро открыла офис", hours_ago=1),
        news("fresh-term", "Спрос на NPK вырос", hours_ago=0),
        news("other", "Футбольный матч перенесли"),
    ]
    top = rank(company, items, NOW, k=3)
    assert [m.news_id for m in top] == ["new-name", "fresh-term", "old-name"]
    assert all(m.score > 0 for m in top)


def test_rank_without_freshness_breaks_ties_by_date(company):
    items = [news("b", "ТУ-Агро открыла склад", hours_ago=10), news("a", "ТУ-Агро открыла офис", hours_ago=1)]
    top = rank(company, items, NOW, weights=Weights(half_life_hours=None))
    assert [m.news_id for m in top] == ["a", "b"]
