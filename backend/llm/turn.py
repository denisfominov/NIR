"""Чья очередь к модели: пока сервис считает для пользователя, фоновая работа ждет.

Локальная модель отвечает на запросы по одному. Внутри сервиса чтение заранее уступает пользователю, а перевод новостей
идет в процессе сборщика и о нем не знал: 28 декабря проверка одной новости ждала перевод 26 секунд вместо 0,7. Сервис
на время расчета держит общую блокировку файла рядом с базой новостей, фоновая работа проверяет, свободен ли он. Если
процесс завершится, система снимет блокировку сама.
"""

import math
import time
from contextlib import contextmanager

from backend.config import get_settings

try:
    import fcntl
except ImportError:                                       # в Windows такой блокировки нет, там фон не уступает
    fcntl = None

PAUSE = 1.0                                               # секунд между проверками, свободна ли модель


class Taken(Exception):
    """Модель понадобилась пользователю."""


def _file():
    return get_settings().news_db_path.with_name("model.lock").open("a")


@contextmanager
def taken():
    """Расчет для пользователя. Несколько таких расчетов друг другу не мешают."""
    if fcntl is None:
        yield
        return
    with _file() as file:
        fcntl.flock(file, fcntl.LOCK_SH)
        yield


def busy() -> bool:
    if fcntl is None:
        return False
    with _file() as file:
        try:
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False


def stop() -> None:
    """Для `tick` клиента: начатый фоновый ответ обрывается, как только модель нужна пользователю."""
    if busy():
        raise Taken


def wait(until: float = math.inf) -> bool:
    """Ждет, пока модель освободится. False – не дождалась: по часам `time.monotonic` наступил момент `until`."""
    while time.monotonic() < until:
        if not busy():
            return True
        time.sleep(PAUSE)
    return False
