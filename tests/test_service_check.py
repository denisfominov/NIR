"""Сравнение вариантов сервиса на новых днях: таблица и ее пересчет по сохраненным лентам."""
import json
import sys

from backend.eval import report, service_check


def example() -> dict:
    feeds = {service_check.PLAIN: ["b", "a"], service_check.CHECKED: ["a"], service_check.SERVICE: ["c"],
             service_check.SIMILAR: ["b"]}
    return {"news": 3, "tops": {"magnit": feeds}, "grades": {"magnit": {"a": 3, "b": 1}},
            "under": {"magnit": ["a"]}, "extra": {"magnit": ["b", "c"]},
            "near": {"magnit": ["b", "a", "c"]}, "worded": {"magnit": ["a"]}, "pairs": {}, "named": {"magnit": ["b"]}}


def test_table_compares_variants(monkeypatch, tmp_path):
    monkeypatch.setattr(report, "RESULTS", tmp_path)
    text = service_check.write(example())
    assert f"| {service_check.PLAIN} | 0.797 (0.797–0.797) |" in text
    assert f"| {service_check.CHECKED} | 0.826 (0.826–0.826) |" in text
    assert "| 1 из 1 | 1 из 1 | 0.0% |" in text.split(f"| {service_check.SIMILAR}")[1].splitlines()[0]
    assert "| 0 из 1 | 0 из 1 | 100.0% |" in text                       # новость без оценки считается не о компании
    assert "| 0 из 1 |" in text and "без оценки: 1" in text
    assert "проверка убрала 2, с оценкой судьи 1, важных среди них 0" in text
    assert "новостей с оценкой: 2, у 1 из них слова профиля есть" in text
    assert "Связаны с компанией 2, важных 1. Поиск остается" in text


def test_table_from_saved_feeds_needs_no_news_and_no_model(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(report, "RESULTS", tmp_path)
    monkeypatch.setattr(service_check, "SAVED", tmp_path / "saved.json")
    for step in ("build", "assess", "mark_named", "save"):
        monkeypatch.setattr(service_check, step, None)
    (tmp_path / "saved.json").write_text(json.dumps(example()), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["service_check", "--from-runs"])
    service_check.main()
    assert "0.797" in capsys.readouterr().out and "0.797" in (tmp_path / "service-check.md").read_text(encoding="utf-8")
