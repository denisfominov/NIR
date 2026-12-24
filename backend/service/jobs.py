"""Долгие расчеты в фоновом потоке: страница повторяет запрос и показывает прогресс, пока расчет не готов.

Расчет, о котором `ABANDONED` секунд никто не спрашивал, останавливается: страницу закрыли или переключили компанию.
Локальная модель отвечает на запросы по одному, и брошенный расчет задерживал бы следующий. Прочитанные новости
остаются в кэше ответов, поэтому повторный запрос продолжит с того же места.
"""

import math
import threading
import time

ABANDONED = 90        # секунд; из неактивной вкладки браузер опрашивает сервер раз в минуту
WAIT = 1.0            # столько ждет сам запрос: быстрый расчет отдается сразу, без экрана прогресса
KEEP = 100            # готовых расчетов в памяти


class Cancelled(Exception):
    """Расчет больше никому не нужен."""


class Job:
    """Один расчет. `work` получает его первым аргументом, пишет в `total` объем работы и вызывает `step`."""

    def __init__(self, work):
        self.done = self.total = 0
        self.result, self.error, self.cancelled, self.finished = None, "", False, None
        self.polled = time.monotonic()
        self.thread = threading.Thread(target=self._run, args=(work,), daemon=True)
        self.thread.start()

    def step(self, count: int = 1) -> None:
        self.done += count
        if time.monotonic() - self.polled > ABANDONED:
            raise Cancelled

    def _run(self, work) -> None:
        try:
            self.result = work(self)
        except Cancelled:
            self.cancelled = True
        except Exception as error:                        # noqa: BLE001 – ошибка потока показывается на странице
            self.error = str(error) or type(error).__name__
        self.finished = time.monotonic()


JOBS: dict[tuple, Job] = {}
LOCK = threading.Lock()


def poll(key: tuple, work, max_age: float = math.inf) -> Job:
    """Расчет с этим ключом: идущий, готовый не дольше `max_age` секунд назад или новый. Ошибка отдается один раз,
    следующий запрос считает заново."""
    with LOCK:
        job = JOBS.get(key)
        old = job is not None and job.finished is not None and time.monotonic() - job.finished > max_age
        if job is None or job.cancelled or old:
            JOBS.pop(key, None)
            if len(JOBS) >= KEEP:
                del JOBS[next(iter(JOBS))]
            job = JOBS[key] = Job(work)
        job.polled = time.monotonic()
    job.thread.join(WAIT)
    if job.error:
        JOBS.pop(key, None)
    return job
