"""Очередь долгих расчетов: страница повторяет запрос и показывает место в очереди и прогресс, пока расчет не готов.

Локальная модель отвечает на запросы по одному, поэтому расчеты выполняет один поток в порядке поступления. Расчет, о
котором `ABANDONED` секунд никто не спрашивал, останавливается или пропускается: страницу закрыли или переключили
компанию. Очередь живет в памяти. После перезапуска сервиса открытая страница снова поставит свой расчет, а новости,
которые модель успела прочитать, возьмутся из кэша ответов.
"""

import math
import queue
import threading
import time

from backend.llm import turn

ABANDONED = 90        # секунд; из неактивной вкладки браузер опрашивает сервер раз в минуту
WAIT = 1.0            # столько ждет сам запрос: быстрый расчет отдается сразу, без экрана прогресса
KEEP = 100            # готовых расчетов в памяти


class Cancelled(Exception):
    """Расчет больше никому не нужен."""


class Job:
    """Один расчет. `work` получает его первым аргументом, пишет в `total` объем работы, в `label`, чем она занята, и
    вызывает `step`. В `partial` может лежать готовая часть результата."""

    def __init__(self, work):
        self.done, self.total, self.label = 0, 0, ""
        self.result, self.error, self.cancelled, self.finished = None, "", False, None
        self.partial = None
        self.polled = time.monotonic()
        self.work, self.ready = work, threading.Event()

    def step(self, count: int = 1) -> None:
        self.done += count
        self.check()

    def check(self) -> None:
        if time.monotonic() - self.polled > ABANDONED:
            raise Cancelled

    def run(self) -> None:
        try:
            self.check()                                  # пока расчет ждал очереди, страницу могли закрыть
            self.result = self.work(self)
        except Cancelled:
            self.cancelled = True
        except Exception as error:                        # noqa: BLE001 – ошибка потока показывается на странице
            self.error = str(error) or type(error).__name__
        self.finished = time.monotonic()
        self.ready.set()


JOBS: dict[tuple, Job] = {}
QUEUE: queue.Queue[Job] = queue.Queue()
LOCK = threading.Lock()


def _work() -> None:
    while True:
        job = QUEUE.get()
        with turn.taken():
            job.run()


threading.Thread(target=_work, daemon=True).start()


def busy() -> bool:
    """Идет или ждет очереди хотя бы один расчет."""
    with LOCK:
        return any(job.finished is None for job in JOBS.values())


def ahead(job: Job) -> int:
    """Сколько расчетов выполнится раньше этого, вместе с идущим."""
    with LOCK:
        waiting = [one for one in JOBS.values() if one.finished is None]
    return waiting.index(job) if job in waiting else 0


def poll(key: tuple, work, max_age: float = math.inf, wait: float | None = None) -> Job:
    """Расчет с этим ключом: идущий, готовый не дольше `max_age` секунд назад или новый. Ошибка отдается один раз,
    следующий запрос считает заново. `wait` – сколько секунд ждать результата, обычно `WAIT`."""
    with LOCK:
        job = JOBS.get(key)
        old = job is not None and job.finished is not None and time.monotonic() - job.finished > max_age
        if job is None or job.cancelled or old:
            JOBS.pop(key, None)
            if len(JOBS) >= KEEP:
                del JOBS[next(iter(JOBS))]
            job = JOBS[key] = Job(work)
            QUEUE.put(job)
        job.polled = time.monotonic()
    job.ready.wait(WAIT if wait is None else wait)
    if job.error:
        with LOCK:                                        # из другой вкладки расчет уже могли начать заново
            if JOBS.get(key) is job:
                del JOBS[key]
    return job
