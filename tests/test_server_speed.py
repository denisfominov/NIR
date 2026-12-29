"""Таблица замера настроек сервера модели: `backend/eval/server_speed.py`."""

from backend.eval import report, server_speed


def _run(seconds: float, score: float, kind: str, accepted: int = 0) -> dict:
    served = {"prompt_n": 10, "prompt_ms": 5, "predicted_n": 100, "predicted_ms": 9000,
              "draft_n": 50 if accepted else 0, "draft_n_accepted": accepted}
    return {"context": {"lenta|1": score, "lenta|2": 0.0}, "context_seconds": seconds, "context_server": served,
            "impact": {"lenta|1": {"kind": kind}}, "impact_seconds": seconds * 10, "impact_server": served,
            "swapins": 3}


def test_variants_are_compared_with_usual_settings(tmp_path, monkeypatch):
    monkeypatch.setattr(report, "RESULTS", tmp_path)
    text = server_speed.write({"обычные настройки": [_run(2.0, 1.5, "спрос"), _run(4.0, 1.5, "спрос")],
                               "угадывание": [_run(1.5, 1.2, "цены", accepted=20)]})
    usual, guess = [row for row in text.splitlines() if row.startswith("| ")][1:]
    assert usual == ("| обычные настройки | 1.50 (1.00–2.00) | 1.00 | 30.00 (20.00–40.00) | 1.00 | 90 | – | 0.00 "
                     "| 1 из 1 | 6 |")
    assert guess == ("| угадывание | 0.75 (0.75–0.75) | 2.00 | 15.00 (15.00–15.00) | 2.00 | 90 | 40% | 0.30 "
                     "| 0 из 1 | 3 |")
    assert (tmp_path / "server-speed.md").read_text(encoding="utf-8") == text
