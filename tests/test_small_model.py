"""Меньшая модель в проверке новостей: `backend/eval/small.py`."""

from backend.eval import depth, report, small

KNOWN = {"first": {"lenta": ["a", "b", "c"]}, "base": {"lenta": {"a": 3.0, "b": 2.0, "c": 1.0}},
         "scores": {"lenta": {"a": 0.0, "b": 1.0, "c": 3.0}}}
DATA = {"model": "малая", "scores": {"lenta": {"a": 2.0, "b": 0.0, "c": 2.0}}, "seconds": [0.2, 0.3, 0.4]}


def test_small_model_replaces_or_filters():
    tops = small.orders(DATA, KNOWN)
    assert tops[small.BASE] == {"lenta": ["c", "b"]}                    # 1 · 3 и 2 · 1, «a» посторонняя
    assert tops[small.SMALL] == {"lenta": ["a", "c"]}
    assert tops[small.BOTH] == {"lenta": ["c"]}                         # «b» убрала малая модель, «a» – основная


def test_table_shows_time_and_lost_news(tmp_path, monkeypatch):
    monkeypatch.setattr(report, "RESULTS", tmp_path)
    text = small.write(DATA, KNOWN, small.orders(DATA, KNOWN), {"lenta": {"a": 0, "b": 2, "c": 1}})
    assert f"На ответ уходит 0.30 с, у основной модели {depth.CHECK} с." in text
    assert "меньшая убрала бы 1: с оценкой судьи 2–3 – 1," in text
    assert (tmp_path / "small.md").read_text(encoding="utf-8") == text
