"""Дообучение M5 для ленты сервиса: разметка dev и отметки пользователя.

    uv run python -m backend.service.training

Модель сохраняется в `results/m5-service.pkl`, ее берет только лента сервиса, в эксперименте она не участвует.
"""

import pickle
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from backend import feedback
from backend.company.load import load_profiles
from backend.eval import m5, report
from backend.match import dense, learned
from backend.news.store import connect
from backend.news.window import load_window


def feedback_data(db: Path | None = None, embedder=None) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Отметки пользователя из ленты: «полезно» – важная новость, «не по делу» – нет. Признаки считаются по окну
    ленты, в которой стояла отметка."""
    conn, companies = connect(db), load_profiles()
    X, y, groups = [], [], []
    for row in feedback.all_votes(feedback.connect()):
        company, at = companies.get(row["company_id"]), datetime.fromisoformat(row["at"])
        window = load_window(conn, at - timedelta(hours=row["hours"]), at)
        rows = [i for i, item in enumerate(window) if item["id"] == row["news_id"]]
        if company is None or not rows:
            continue
        X.append(learned.features(company, window, at, embedder)[rows])
        y.append(row["vote"] > 0)
        groups.append(company.id)
    if not X:
        return np.empty((0, len(learned.FEATURES))), np.array([]), []
    return np.vstack(X), np.asarray(y, dtype=int), groups


def train(db: Path | None = None, embedder=None) -> learned.Training:
    """M5 для ленты сервиса: разметка dev и отметки пользователя. В эксперименте эта модель не участвует."""
    X, y, groups = m5.training_data(db, embedder)
    fx, fy, fgroups = feedback_data(db, embedder)
    training = learned.train(np.vstack([X, fx]), np.concatenate([y, fy]).astype(int), groups + fgroups)
    print(f"отметок пользователя: {len(fy)}, из них «полезно»: {int(fy.sum()) if len(fy) else 0}")
    report.RESULTS.mkdir(exist_ok=True)
    (report.RESULTS / "m5-service.pkl").write_bytes(pickle.dumps({"training": training}))
    return training


if __name__ == "__main__":
    print(learned.format_training(train(embedder=dense.make_embedder())))
