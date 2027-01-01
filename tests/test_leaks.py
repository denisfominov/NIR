import shutil

from backend.eval import leaks


def test_shuffled_grades_leave_no_advantage():
    mixed = leaks.shuffled()
    assert abs(mixed[leaks.analogs.OURS] - mixed[leaks.analogs.WORDS]) < 0.01


def test_the_result_holds_without_suspicious_news():
    data = leaks.json.loads(leaks.SAVED.read_text(encoding="utf-8"))
    tops, judges, versus = leaks.feeds()["service"]
    dropped = set(data["service"]["text"]) | set(data["service"]["page"])
    for one, other in versus:
        for grades in judges.values():
            ours, theirs = (leaks.without(tops, grades, way, dropped) for way in (one, other))
            assert leaks.metrics.paired_permutation_test(ours, theirs) < 0.05


def test_dropped_news_leave_both_the_feed_and_the_best_order():
    tops, grades = {"а": {"лента": ["n1", "n2"]}}, {"а": {"n1": 0, "n2": 2}}
    assert leaks.without(tops, grades, "лента", {"n1"}) == [1.0]


def test_saved_table_matches_the_data(tmp_path, monkeypatch):
    text = leaks.SAVED.with_suffix(".md").read_text(encoding="utf-8")
    shutil.copy(leaks.SAVED, tmp_path)
    monkeypatch.setattr(leaks, "SAVED", tmp_path / leaks.SAVED.name)
    assert leaks.write() == text
