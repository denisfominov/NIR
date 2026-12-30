import json
import shutil

from backend.company.load import load_profiles
from backend.eval import week
from backend.match.score import Weights
from backend.service import feed


def test_page_row_uses_the_ageing_of_the_weekly_page():
    assert week.WAYS[week.PAGE] == (feed.aged(week.HOURS).half_life_hours, True)


def test_order_follows_the_answer_of_the_model(monkeypatch):
    company = load_profiles()["phosagro"]
    news = [{"id": name, "title": "Апатит подорожал", "summary": "", "body": "", "source": "ТАСС", "source_id": "tass",
             "url": "https://e.ru", "published_at": f"2026-12-2{day}T10:00:00+00:00"}
            for name, day in (("a", 4), ("b", 5), ("c", 6))]
    monkeypatch.setattr(week.feed, "by_meaning", lambda *args: [])
    monkeypatch.setattr(week.context, "read", lambda client, company, items: {"a": 3.0, "b": 1.0, "c": 0.0})
    assert week.ranked(None, company, news, Weights().half_life_hours, rivals=False) == ["a", "b"]


def test_saved_table_matches_the_scores(tmp_path, monkeypatch):
    text = week.SAVED.with_suffix(".md").read_text(encoding="utf-8")
    shutil.copy(week.SAVED, tmp_path)
    monkeypatch.setattr(week, "SAVED", tmp_path / week.SAVED.name)
    assert week.write(json.loads(week.SAVED.read_text(encoding="utf-8"))) == text
