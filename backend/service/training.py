"""Дообучение M5 для ленты сервиса: разметка dev и отметки пользователя.

    uv run python -m backend.service.training

Признаки размеченных пар dev берутся готовыми из `results/m5-dev.csv`, база новостей dev для этого не нужна. Модель
сохраняется рядом с базой новостей в `m5-service.pkl`, ее берет только лента сервиса, в эксперименте она не участвует.
Кнопка «Обучить на отметках» на странице делает то же самое в фоновом потоке.

Каждая отметка дает две строки обучающей выборки: «полезно» – обе важные, «неважно» – обе неважные, «средне» – одна
важная и одна неважная. Так «средне» тянет вероятность к половине, а отметка пользователя весит вдвое больше оценки
судьи.
"""

import pickle
import threading
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from backend.company import store
from backend.config import get_settings
from backend.eval import m5, report
from backend.match import dense, learned
from backend.news.store import connect, members
from backend.news.window import load_window
from backend.service import feedback

ROWS = {"useful": (True, True), "medium": (True, False), "useless": (False, False)}
STATE = {"state": "idle"}             # обучение одно на сервис
LOCK = threading.Lock()


def model_path() -> Path:
    return get_settings().news_db_path.with_name("m5-service.pkl")


def current_model() -> Path:
    """Модель M5 для ленты: дообученная на отметках, а если ее нет – модель эксперимента. В репозитории файла модели
    нет, поэтому после установки она за несколько секунд обучается заново на тех же строках dev."""
    first = model_path().with_name("m5-start.pkl")
    with LOCK:
        for path in (model_path(), report.RESULTS / "m5.pkl", first):
            if path.exists():
                return path
        store.write_whole(first, pickle.dumps({"training": learned.train(*m5.saved_data())}))
    return first


def untaught(marks) -> int:
    """Сколько отметок поставлено или изменено после последнего обучения."""
    path = model_path()
    trained = datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat() if path.exists() else ""
    return sum(mark["created_at"] > trained for mark in marks)


def feedback_data(db: Path | None = None, embedder=None) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Признаки, ответы и группы (компании) отметок. Признаки считаются по окну ленты, в которой стояла отметка, один
    раз на все отметки этой ленты."""
    companies, X, y, groups = store.profiles(), [], [], []
    with closing(connect(db)) as conn, closing(feedback.connect()) as saved:
        feeds: dict[tuple, dict[str, str]] = {}
        for row in feedback.marks(saved):
            if row["reason"] == "known":                     # новость по делу, просто ее уже видели
                continue
            grades = feeds.setdefault((row["company_id"], row["at"], row["hours"]), {})
            grades.update(dict.fromkeys(members(conn, row["news_id"]), row["grade"]))
        for (cid, moment, hours), grades in feeds.items():
            at = datetime.fromisoformat(moment)
            window = load_window(conn, at - timedelta(hours=hours), at)
            rows = [i for i, item in enumerate(window) if item["id"] in grades]
            if cid not in companies or not rows:
                continue
            X.append(np.repeat(learned.features(companies[cid], window, at, embedder, rows), 2, axis=0))
            y += [important for i in rows for important in ROWS[grades[window[i]["id"]]]]
            groups += [cid] * 2 * len(rows)
    if not X:
        return np.empty((0, len(learned.FEATURES))), np.array([]), []
    return np.vstack(X), np.asarray(y, dtype=int), groups


def train(db: Path | None = None, embedder=None) -> tuple[learned.Training, int]:
    """Обученная модель и число отметок, попавших в обучение: части новостей уже может не быть в базе."""
    X, y, groups = m5.saved_data()
    if embedder is None:                                     # без модели эмбеддингов близости M2 нет и у новых новостей
        X[:, learned.FEATURES.index("близость M2")] = 0
    marked_X, marked_y, companies = feedback_data(db, embedder)
    training = learned.train(np.vstack([X, marked_X]), np.concatenate([y, marked_y]).astype(int), groups + companies)
    store.write_whole(model_path(), pickle.dumps({"training": training}))
    return training, len(marked_y) // 2


def start(marks: int) -> dict:
    """Запускает обучение в фоне, если оно еще не идет."""
    with LOCK:
        if STATE["state"] != "running":
            STATE.clear()
            STATE.update(state="running", marks=marks)
            threading.Thread(target=_work, daemon=True).start()
    return STATE


def _work() -> None:
    try:
        _, used = train(embedder=dense.make_embedder())   # кэш векторов привязан к потоку
    except Exception as error:                            # noqa: BLE001 – ошибка показывается на странице
        STATE.update(state="error", error=str(error))
        return
    STATE.update(state="done", used=used, finished=datetime.now(timezone.utc).isoformat(timespec="seconds"))


if __name__ == "__main__":
    trained, count = train(embedder=dense.make_embedder())
    print(f"отметок пользователя: {count}")
    print(learned.format_training(trained))
