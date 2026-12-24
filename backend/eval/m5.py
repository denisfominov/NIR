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
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from backend.company.load import load_profiles
from backend.eval import labels, metrics, report
from backend.eval.slice import load_set, weeks
from backend.match import learned

DATA = "m5-dev.csv"
TREES = [50, 200]                    # число деревьев, из которых выбирает `fit_grades`


def training_data(db: Path | None = None, embedder=None, unpooled: int = 1,
                  graded: bool = False) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Признаки и ответы (оценка 2–3 или нет) пар dev, группа – компания. С `graded` ответ – сама оценка 0–3.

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
            y += [grades[window[i]["id"]] for i in rows] + [0] * len(extra)
            groups += [cid] * (len(rows) + len(extra))
    if not X:
        return np.empty((0, len(learned.FEATURES))), np.array([]), []
    answers = np.asarray(y, dtype=int)
    return np.vstack(X), answers if graded else (answers >= metrics.RELEVANT_FROM).astype(int), groups


def fit_pairs(X: np.ndarray, grades: np.ndarray, groups: list[str], C: float):
    """Вариант M5, который учится порядку (RankSVM с логистической потерей): из каждых двух новостей одной компании с
    разными оценками 0–3 выше должна стоять новость с большей оценкой, вес пары – разность оценок, как в nDCG.

    Модель линейная и на тех же признаках, поэтому логистическая регрессия учится на разностях признаков, а ее веса
    применяются к самой новости: порядок по вероятности совпадает с порядком по сумме весов.
    """
    scaler, groups = StandardScaler().fit(X), np.asarray(groups)
    Z, differences, weights = scaler.transform(X), [], []
    for cid in dict.fromkeys(groups):
        rows = np.flatnonzero(groups == cid)
        higher, lower = np.nonzero(grades[rows][:, None] > grades[rows][None, :])
        differences.append(Z[rows[higher]] - Z[rows[lower]])
        weights.append(grades[rows[higher]] - grades[rows[lower]])
    pairs, weight = np.vstack(differences), np.concatenate(weights).astype(float)
    if not len(pairs):
        raise ValueError("нет новостей одной компании с разными оценками")
    sign = np.where(np.arange(len(pairs)) % 2, 1, -1)              # половина пар перевернута, чтобы классов было два
    weight *= len(X) / weight.sum()                                # тогда C значит то же, что в основной M5
    model = LogisticRegression(C=C, fit_intercept=False, max_iter=2000)
    return make_pipeline(scaler, model.fit(pairs * sign[:, None], sign, sample_weight=weight))


def fit_grades(X: np.ndarray, grades: np.ndarray, groups: list[str], trees: int):
    """Вариант M5, который предсказывает саму оценку 0–3: градиентный бустинг с квадратичной ошибкой."""
    return HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=trees, random_state=0).fit(X, grades)


def mean_ndcg(scores: np.ndarray, grades: np.ndarray, groups: list[str]) -> float:
    """Средний по компаниям nDCG@10 порядка по `scores`. Компании без новостей с оценкой выше 0 не считаются."""
    groups, found = np.asarray(groups), []
    for cid in dict.fromkeys(groups):
        rows = np.flatnonzero(groups == cid)
        if grades[rows].any():
            order = rows[np.argsort(-scores[rows], kind="stable")]
            found.append(metrics.ndcg_at_k([str(i) for i in order], {str(i): int(grades[i]) for i in rows}, 10))
    return float(np.mean(found)) if found else 0.0


def search(fit, grid, X: np.ndarray, grades: np.ndarray, groups: list[str]):
    """Модель `fit(X, grades, groups, параметр)` с параметром, лучшим по nDCG@10 на отложенных компаниях."""
    groups, quality = np.asarray(groups), []
    for value in grid:
        scores = np.zeros(len(X))
        for train_part, test_part in GroupKFold(min(learned.FOLDS, len(set(groups)))).split(X, grades, groups):
            model = fit(X[train_part], grades[train_part], groups[train_part], value)
            scores[test_part] = learned.scores(model, X[test_part])
        quality.append(mean_ndcg(scores, grades, groups))
    best = grid[int(np.argmax(quality))]
    return fit(X, grades, groups, best), best


def variants(db: Path | None = None, embedder=None) -> dict[str, object]:
    """Варианты M5 для абляции test: те же признаки и та же разметка dev, но учится модель на оценках 0–3, а не на
    ответе «важна или нет». В пул они не входят."""
    data = training_data(db, embedder, graded=True)
    return {"M5 обучение порядку пар": search(fit_pairs, learned.C_GRID, *data)[0],
            "M5 бустинг по оценке 0–3": search(fit_grades, TREES, *data)[0]}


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
