import json
import shutil

import pytest

from backend.eval import analogs
from backend.llm.client import LLMUnavailable

DATA = {"named": {"а": ["n1"], "б": []},
        "tops": {cid: {analogs.OURS: ["n1", "n2"], analogs.WORDS: ["n3", "n1"]} for cid in "аб"},
        "old": {f"{cid}/{news_id}": grade for cid in "аб"
                for news_id, grade in (("n1", 2), ("n2", 1), ("n3", None))},
        "new": {f"{cid}/{news_id}": score for cid in "аб"
                for news_id, score in (("n1", 2.4), ("n2", 1.2), ("n3", 0.1))}}


def test_news_without_an_answer_counts_as_unimportant():
    lines = [line for line in analogs.compared(DATA) if line.startswith(f"| {analogs.WORDS}")]
    assert [line.split("|")[-4:-1] for line in lines] == [[" 2 из 4 ", " 1 из 1 ", " 50% "]] * 2


def test_companies_of_one_industry_count_once():
    assert analogs.bisect_left(analogs.SECTIONS, 6) == analogs.bisect_left(analogs.SECTIONS, 7)      # нефть и руда
    header = next(line for line in analogs.compared(DATA) if line.startswith("| Способ"))
    assert "p, 1 отраслей" in header                      # у обеих компаний примера нет ОКВЭД, отрасль общая


def test_judge_is_asked_again_while_the_server_loads_a_model(monkeypatch):
    monkeypatch.setattr(analogs.time, "sleep", lambda seconds: None)
    answers = [LLMUnavailable("загрузка"), 2]

    def ask():
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer
    assert analogs.patient(ask) == 2
    assert analogs.patient(lambda: (_ for _ in ()).throw(LLMUnavailable("нет")), attempts=2) is None


def test_table_is_not_written_while_grades_are_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(analogs, "SAVED", tmp_path / "analogs.json")
    analogs.save({**DATA, "new": {}, "old": {}, "tops": {str(n): DATA["tops"]["а"] for n in range(9)}})
    with pytest.raises(SystemExit):
        analogs.write()
    assert not (tmp_path / "analogs.md").exists()


def test_saved_table_matches_the_grades(tmp_path, monkeypatch):
    text = analogs.SAVED.with_suffix(".md").read_text(encoding="utf-8")
    shutil.copy(analogs.SAVED, tmp_path)
    monkeypatch.setattr(analogs, "SAVED", tmp_path / analogs.SAVED.name)
    assert analogs.write() == text and len(json.loads(analogs.SAVED.read_text(encoding="utf-8"))["tops"]) == 24
