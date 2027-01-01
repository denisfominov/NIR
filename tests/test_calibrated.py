import json
import shutil

from backend.eval import calibrated


def test_score_becomes_a_grade_by_the_chosen_limits():
    assert [calibrated.step(score) for score in (0.0, 0.99, 1.0, 1.76, 1.8, 1.91, 3.0)] == [0, 0, 1, 1, 2, 3, 3]


def test_new_judge_is_compared_on_pairs_that_all_three_graded():
    rows = calibrated.by_human(json.loads(calibrated.SAVED.read_text(encoding="utf-8")))
    assert (len(rows), sum(row["held"] for row in rows)) == (391, 196)


def test_later_pairs_are_not_the_ones_used_for_calibration():
    saved = json.loads(calibrated.SAVED.read_text(encoding="utf-8"))
    rows = calibrated.later(saved)
    assert (len(rows), sum(row["held"] for row in rows)) == (248, 135)      # у двух пар основной судья не ответил
    assert not {key.split("/", 1)[1] for key in saved["human"] if key.startswith("order/")} & {
        key.split("/", 1)[1] for key in saved["human"] if not key.startswith("order/")}


def test_equal_judges_have_no_gap():
    rows = [{"company": cid, "human": grade, "old": grade, "new": grade} for cid in "аб" for grade in (0, 1, 2, 3)]
    assert calibrated.closer(rows, draws=20) == (0.0, 0.0, 0.0)


def test_feeds_without_grades_are_left_out():
    assert calibrated.compared({"human": {}, "old": {}}) == []


def test_saved_table_matches_the_scores(tmp_path, monkeypatch):
    text = calibrated.SAVED.with_suffix(".md").read_text(encoding="utf-8")
    shutil.copy(calibrated.SAVED, tmp_path)
    monkeypatch.setattr(calibrated, "SAVED", tmp_path / calibrated.SAVED.name)
    assert calibrated.write() == text
