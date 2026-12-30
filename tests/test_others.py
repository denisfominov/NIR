import json

from backend.eval import others

RIGHT = {"part": "held", "industry": ["trade"], "model": "trade"}
DATA = {"companies": [{"name": "А", "kind": "wiki", "words": "", **RIGHT},
                      {"name": "Б", "kind": "small", "words": "trade", **RIGHT}],
        "feeds": {"А": {"BM25": ["n1", "n2"], "words": ["n2"], "model": ["n1", "n3"]}},
        "grades": {"А": {"n1": 1, "n2": 0, "n3": 2}}}


def test_places_left_empty_count_against_the_feed():
    assert others.about(DATA, "А", "model") == 0.2 and others.about(DATA, "А", "BM25") == 0.1


def test_industry_is_counted_only_where_it_comes_from_the_article():
    assert others.industries(DATA["companies"])[-1] == "| случайные, отложенные | 1 | 0 | 1 | 1.000 |"


def test_saved_table_matches_the_data(tmp_path, monkeypatch):
    text = (others.report.RESULTS / "others.md").read_text(encoding="utf-8")
    monkeypatch.setattr(others.report, "RESULTS", tmp_path)
    assert others.write() == text and json.loads(others.SAVED.read_text(encoding="utf-8"))["feeds"]
