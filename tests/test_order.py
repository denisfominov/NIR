import shutil

from backend.eval import order


def test_every_news_of_the_top_tens_is_graded():
    grades = order.human()
    tops = order.json.loads(order.SAVED.read_text(encoding="utf-8"))
    assert len(tops) == 24
    assert all(news_id in grades[cid] for cid, feeds in tops.items() for top in feeds.values() for news_id in top)


def test_order_is_chosen_without_the_company_it_is_measured_on():
    scores = {order.NOW: [0.5, 0.5, 0.5], "один случай": [1.0, 0.4, 0.4], "ровный": [0.6, 0.6, 0.6]}
    ways, found = order.chosen(scores)
    assert ways[0] == "ровный" and found[0] == 0.6        # без первой компании вариант «один случай» худший


def test_saved_table_matches_the_grades(tmp_path, monkeypatch):
    text = order.SAVED.with_suffix(".md").read_text(encoding="utf-8")
    shutil.copy(order.SAVED, tmp_path)
    monkeypatch.setattr(order, "SAVED", tmp_path / order.SAVED.name)
    assert order.write() == text
