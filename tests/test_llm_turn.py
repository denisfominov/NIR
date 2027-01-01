"""Очередь к модели: расчет пользователя идет первым, фоновая работа другого процесса ждет."""
import subprocess
import sys
import time

import pytest

from backend.config import get_settings
from backend.llm import turn
from backend.service import jobs


@pytest.fixture(autouse=True)
def base(tmp_path, monkeypatch):
    monkeypatch.setenv("NEWS_DB_PATH", str(tmp_path / "news.db"))
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_background_waits_while_the_model_is_taken():
    assert not turn.busy() and turn.wait()
    with turn.taken(), turn.taken():                      # два расчета пользователя друг друга не ждут
        assert turn.busy() and not turn.wait(time.monotonic() + 0.01)
        with pytest.raises(turn.Taken):
            turn.stop()
    turn.stop()


def test_another_process_sees_that_the_model_is_taken():
    asked = [sys.executable, "-c", "from backend.llm import turn; print(turn.busy())"]
    with turn.taken():
        assert subprocess.run(asked, capture_output=True, text=True).stdout.strip() == "True"
    assert subprocess.run(asked, capture_output=True, text=True).stdout.strip() == "False"


def test_user_job_takes_the_model():
    job = jobs.poll(("проверка очереди",), lambda job: turn.busy(), wait=5)
    assert job.result is True
