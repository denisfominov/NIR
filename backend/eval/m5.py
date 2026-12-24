"""Обучение M5 на разметке dev.

Обучающие строки – пары «компания – новость» из dev с признаками `backend/match/learned.py`. Обученная модель хранится в
`results/m5.pkl`, и пул и отчет по test берут одну и ту же. Сама выборка лежит рядом в `results/m5-dev.csv`: для
признаков нужны тексты новостей, а в репозитории их нет. По этому файлу сервис дообучает модель на отметках пользователя
(`backend/service/training.py`).
"""

import csv
import hashlib
import pickle
import random
from pathlib import Path

import numpy as np

from backend.company.load import load_profiles
from backend.eval import labels, metrics, report
from backend.eval.slice import load_set, weeks
from backend.match import learned

DATA = "m5-dev.csv"


def training_data(db: Path | None = None, embedder=None, unpooled: int = 1) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Признаки и ответы (оценка 2–3 или нет) пар dev, группа – компания.

    Размеченные пары – это первые десятки методов, а ранжировать M5 будет все новости окна. Чтобы модель видела и
    новости, которые не нашел ни один метод, к каждой ленте добавляется столько же случайных новостей вне пула
    (`unpooled` на одну размеченную) с ответом «неважна» – то же допущение, что в оценке.
    """
    items, start, end = load_set(report.SLICES / "dev.json", db)
    by_company = {path.stem: labels.read_labels(path) for path in sorted((report.LABELS / "dev").glob("*.csv"))}
    judged = report.week_labels(items, start, end, by_company)
    companies = load_profiles()
    X, y, groups = [], [], []
    for week_start, week_end in weeks(start, end):
        window = [item for item in items if week_start.isoformat() <= item["published_at"] < week_end.isoformat()]
        for cid, company in companies.items():
            week = f"{week_end:%Y-%m-%d}"
            grades = judged.get((cid, week), {})
            rows = [i for i, item in enumerate(window) if item["id"] in grades]
            if not rows:
                continue
            outside = [i for i, item in enumerate(window) if item["id"] not in grades and item["id"] not in
                       by_company.get(cid, {})]
            rng = random.Random(f"m5:{cid}:{week}")
            extra = rng.sample(outside, min(len(outside), unpooled * len(rows)))
            # признаки считаются по всему окну, как при ранжировании: BM25 и его нормировка зависят от всех новостей
            X.append(learned.features(company, window, week_end, embedder)[rows + extra])
            y += [grades[window[i]["id"]] >= metrics.RELEVANT_FROM for i in rows] + [False] * len(extra)
            groups += [cid] * (len(rows) + len(extra))
    if not X:
        return np.empty((0, len(learned.FEATURES))), np.array([]), []
    return np.vstack(X), np.asarray(y, dtype=int), groups


def save_data(X: np.ndarray, y: np.ndarray, groups: list[str]) -> None:
    with (report.RESULTS / DATA).open("w", encoding="utf-8", newline="") as file:
        rows = csv.writer(file, lineterminator="\n")
        rows.writerow(["компания", "важна", *learned.FEATURES])
        rows.writerows([cid, answer, *(f"{value:.6g}" for value in row)] for cid, answer, row in zip(groups, y, X))


def saved_data() -> tuple[np.ndarray, np.ndarray, list[str]]:
    path = report.RESULTS / DATA
    if not path.exists():
        raise ValueError(f"нет файла results/{DATA}, его создает команда `python -m backend.eval.run train`")
    with path.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    return (np.array([[float(row[name]) for name in learned.FEATURES] for row in rows]),
            np.array([int(row["важна"]) for row in rows]), [row["компания"] for row in rows])


def _labels_hash() -> str:
    digest = hashlib.sha256()
    for path in sorted((report.LABELS / "dev").glob("*.csv")):
        digest.update(path.name.encode() + path.read_bytes())
    return digest.hexdigest()


def trained(db: Path | None = None, embedder=None) -> learned.Training | None:
    """Модель для test: сохраненная, а если ее нет – обученная сейчас. Без разметки dev модели нет.

    Вместе с моделью хранится хэш разметки. Если разметка dev изменилась после обучения, об этом пишется
    предупреждение, а модель остается прежней: пул test уже построен с ней.
    """
    if not any((report.LABELS / "dev").glob("*.csv")):
        return None
    path, current = report.RESULTS / "m5.pkl", _labels_hash()
    if path.exists():
        saved = pickle.loads(path.read_bytes())
        if saved["labels"] != current:
            print("разметка dev изменилась после обучения M5, используется сохраненная модель (удалите "
                  f"{path.name}, чтобы обучить заново)")
        return saved["training"]
    data = training_data(db, embedder)
    try:
        training = learned.train(*data)
    except ValueError as error:
        print(f"M5 не обучен: {error}")
        return None
    report.RESULTS.mkdir(exist_ok=True)
    save_data(*data)
    path.write_bytes(pickle.dumps({"labels": current, "training": training}))
    return training
