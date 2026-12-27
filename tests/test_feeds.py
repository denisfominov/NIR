"""Вклад отраслевых изданий: таблица по первым новостям с ними и без них."""
from collections import Counter
from datetime import datetime

from backend.eval import feeds, report


def test_table_compares_feeds_with_and_without_added_sources(monkeypatch, tmp_path):
    monkeypatch.setattr(report, "RESULTS", tmp_path)
    scores = {"new": 2.0, "old": 1.6, "far": 1.0}
    rows = {"magnit": (["new", "old", "far"], ["old", "far"], scores), "mts": (["far"], ["far"], scores)}
    text = feeds.write(rows, Counter({"cnews": 1}), datetime(2026, 12, 24, 10), 3, 1)
    assert "| 20 | 1.0 | 0.5 | +0.5 (" in text and "Прямых связей по изданиям: CNews 1." in text
