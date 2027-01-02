"""Расчеты на пустой базе: файлы из `results/` остаются прежними."""

import sys
from contextlib import closing
from pathlib import Path

import pytest

from backend.config import get_settings
from backend.eval import advice, analogs, control, feeds, impact, service_check
from backend.llm.client import make_client
from backend.news.store import connect


def ask_advice():
    with closing(connect()) as conn:
        advice.ask(make_client(), conn)


@pytest.fixture(autouse=True)
def empty(tmp_path, monkeypatch):
    def forbidden(path, *args, **kwargs):
        raise AssertionError(f"записан файл {path}")
    monkeypatch.setenv("NEWS_DB_PATH", str(tmp_path / "news.db"))
    monkeypatch.setenv("LLM_CACHE_PATH", str(tmp_path / "llm.db"))
    monkeypatch.setenv("LLM_BACKEND", "off")
    monkeypatch.setattr(sys, "argv", ["расчет"])
    monkeypatch.setattr(Path, "write_text", forbidden)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.mark.parametrize("run", [ask_advice, analogs.grade, feeds.main, impact.main, service_check.main])
def test_nothing_is_written_without_the_news(run):
    with pytest.raises(SystemExit, match="файлы не изменены"):
        run()


def test_control_says_that_the_model_is_off():
    with pytest.raises(SystemExit, match="выключена"):
        control.main()
