"""M5 – веса признаков, подобранные по разметке, вместо заданных вручную.

В M3 веса признаков (название 3, фраза профиля 2, тема 1,5 …) заданы экспертно. M5 проверяет, можно ли подобрать их
по данным. Каждая пара «компания – новость» описывается признаками: какие признаки профиля M3 нашлись и были ли они
в заголовке, сомнения M3, возраст новости, балл BM25, близость векторов M2, число лент, где вышла новость. Модель
предсказывает вероятность того, что новость важна (оценка 2–3), лента упорядочена по этой вероятности.

Модель – логистическая регрессия с L2-регуляризацией, признаки стандартизуются в конвейере (Pipeline), чтобы среднее
и масштаб считались только по обучающей части. Важных новостей мало, поэтому классы взвешены (`class_weight`).
Силу регуляризации C подбирает GridSearchCV по логарифмической сетке. Кросс-валидация – GroupKFold по компаниям:
пары одной компании связаны, и при случайном делении модель видела бы ту же компанию в обучении и проверке.
Метрика подбора – средняя точность (площадь под PR-кривой), она подходит при редком классе. Для сравнения тем же
способом оценивается градиентный бустинг, в M5 идет модель с лучшей оценкой на кросс-валидации. Вклад признаков
выбранной модели показывает перестановочная важность на отложенных частях той же кросс-валидации: на сколько падает
средняя точность, если значения признака перемешать. У бустинга весов нет, а важность сравнима для обеих моделей.

Обучение только на dev, оценка только на test: M5 не видит разметку test, поэтому в отчете по dev его нет.
"""

import math
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, GroupKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from backend.company.schema import CompanyProfile
from backend.match.bm25 import index_of, profile_query
from backend.match.dense import NEWS_CHARS, profile_text, unit
from backend.match.score import FOREIGN, INCIDENT, KINDS, matcher_for
from backend.match.tags import news_text

FEATURES = [*KINDS, *(f"{kind} в заголовке" for kind in KINDS), FOREIGN, INCIDENT, "возраст, ч (log)", "BM25",
            "близость M2", "число лент (log)"]
C_GRID = np.logspace(-3, 2, 11)
FOLDS = 5


def features(company: CompanyProfile, items, now: datetime, embedder=None, chosen=None) -> np.ndarray:
    """Матрица признаков новостей окна для одной компании. `chosen` – номера новостей, если нужны не все: балл BM25
    зависит от всего окна, а векторы считаются только для них."""
    chosen = range(len(items)) if chosen is None else chosen
    matcher = matcher_for(company)
    texts = [news_text(item) for item in items]
    index = index_of(tuple(texts))
    query = profile_query(company)
    bm25 = np.array([index.score(query, i) for i in range(len(items))])
    bm25 = bm25 / bm25.max() if len(items) and bm25.max() > 0 else bm25
    dense = np.zeros(len(items))
    if embedder is not None and chosen:
        center = unit(embedder.embed([profile_text(company)])[0])
        vectors = embedder.embed([texts[i][:NEWS_CHARS] for i in chosen])
        dense[list(chosen)] = [float(unit(vector) @ center) for vector in vectors]
    rows = []
    for i in chosen:
        item = items[i]
        evidence = matcher.evidence(item)
        found = {e.kind for e in evidence}
        in_title = {e.kind for e in evidence if e.in_title}
        doubts = matcher.doubts(item, "name" in found)
        age = max((now - datetime.fromisoformat(item["published_at"])).total_seconds() / 3600, 0.0)
        rows.append([*(kind in found for kind in KINDS), *(kind in in_title for kind in KINDS), FOREIGN in doubts,
                     INCIDENT in doubts, math.log1p(age), bm25[i], dense[i], math.log(item.get("group_size") or 1)])
    return np.asarray(rows, dtype=float).reshape(len(chosen), len(FEATURES))


@dataclass
class Training:
    model: object
    chosen: str
    cv: dict[str, float]
    pairs: int
    positives: int
    coefficients: dict[str, float]
    importance: dict[str, float] = field(default_factory=dict)


def candidates():
    logistic = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000))
    return {
        "логистическая регрессия": GridSearchCV(logistic, {"logisticregression__C": C_GRID},
                                                cv=GroupKFold(FOLDS), scoring="average_precision"),
        "градиентный бустинг": HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200,
                                                              class_weight="balanced", random_state=0),
    }


def _fit(name: str, X: np.ndarray, y: np.ndarray, groups: list[str], folds: int):
    model = candidates()[name]
    if isinstance(model, GridSearchCV):
        model.cv = GroupKFold(folds)
        model.fit(X, y, groups=groups)
    else:
        model.fit(X, y)
    return model


def importance(name: str, X: np.ndarray, y: np.ndarray, groups: list[str], folds: int) -> dict[str, float]:
    """Перестановочная важность: падение средней точности на отложенных компаниях, когда признак перемешан.
    Модель каждый раз обучается без отложенных компаний, поэтому важность не завышена подгонкой."""
    groups = np.asarray(groups)
    drops, used = np.zeros(X.shape[1]), 0
    for train_part, test_part in GroupKFold(folds).split(X, y, groups):
        if len(set(y[train_part])) < 2 or len(set(y[test_part])) < 2:
            continue                                   # без важных новостей средняя точность не определена
        model = _fit(name, X[train_part], y[train_part], list(groups[train_part]), max(2, folds - 1))
        found = permutation_importance(model, X[test_part], y[test_part], scoring="average_precision", n_repeats=5,
                                       random_state=0)
        drops, used = drops + found.importances_mean, used + 1
    return dict(zip(FEATURES, (float(d) for d in drops / max(used, 1))))


def train(X: np.ndarray, y: np.ndarray, groups: list[str]) -> Training:
    """Выбор модели по кросс-валидации с группами-компаниями и обучение выбранной на всем dev."""
    if len(set(y)) < 2:
        raise ValueError("в разметке dev нужны и важные, и неважные новости")
    if len(set(groups)) < 3:
        raise ValueError("для кросс-валидации по компаниям нужно хотя бы 3 компании")
    folds = min(FOLDS, len(set(groups)))
    cv = {}
    for name, model in candidates().items():
        params = {}
        if isinstance(model, GridSearchCV):
            # внутренний подбор C тоже делит по компаниям (вложенная кросс-валидация), компаний в нем на одну
            # часть меньше
            model.cv = GroupKFold(max(2, folds - 1))
            params = {"groups": groups}
        scores = cross_val_score(model, X, y, groups=groups, cv=GroupKFold(folds), scoring="average_precision",
                                 params=params)
        cv[name] = float(scores.mean())
    chosen = max(cv, key=cv.get)
    model = _fit(chosen, X, y, groups, folds)
    return Training(model, chosen, cv, len(y), int(y.sum()), coefficients(model),
                    importance(chosen, X, y, groups, folds))


def coefficients(model) -> dict[str, float]:
    """Веса логистической регрессии на стандартизованных признаках: знак и сила вклада каждого признака.
    У бустинга таких весов нет, тогда словарь пустой."""
    if not isinstance(model, GridSearchCV):
        return {}
    weights = model.best_estimator_[-1].coef_[0]
    return dict(zip(FEATURES, (float(w) for w in weights)))


def scores(model, X: np.ndarray) -> np.ndarray:
    """Число, по убыванию которого стоят новости: вероятность важности, а у регрессии – предсказанная оценка."""
    return model.predict_proba(X)[:, 1] if hasattr(model, "predict_proba") else model.predict(X)


class LearnedRanker:
    """M5 с тем же входом и выходом, что у остальных методов."""

    def __init__(self, model, embedder=None):
        self.model = model
        self.embedder = embedder

    def __call__(self, company: CompanyProfile, items, now: datetime, k: int = 10) -> list[str]:
        items = [item for item in items if item["published_at"] <= now.isoformat()]
        if not items:
            return []
        found = scores(self.model, features(company, items, now, self.embedder))
        order = sorted(range(len(items)), key=lambda i: items[i]["published_at"], reverse=True)
        order = sorted(order, key=lambda i: -found[i])
        return [items[i]["id"] for i in order[:k]]


def format_training(training: Training) -> str:
    lines = [f"Обучено на {training.pairs} размеченных парах dev, важных (оценка 2–3): {training.positives}. "
             f"Средняя точность на кросс-валидации по компаниям:"]
    lines += [f"- {name}: {score:.3f}" for name, score in training.cv.items()]
    lines.append(f"\nВ M5 выбрана модель «{training.chosen}».")
    if training.coefficients:
        lines.append(f"C = {training.model.best_params_['logisticregression__C']:.3g}. Веса стандартизованных "
                     "признаков (чем больше по модулю, тем сильнее признак влияет на порядок):\n")
        lines += ["| Признак | вес |", "|---|---|"]
        lines += [f"| {name} | {weight:+.2f} |" for name, weight in
                  sorted(training.coefficients.items(), key=lambda pair: -abs(pair[1]))]
    if training.importance:
        lines.append("\nПерестановочная важность на кросс-валидации по компаниям (на сколько падает средняя точность, "
                     "если перемешать признак):\n")
        lines += ["| Признак | падение |", "|---|---|"]
        lines += [f"| {name} | {drop:+.3f} |" for name, drop in
                  sorted(training.importance.items(), key=lambda pair: -pair[1])]
    return "\n".join(lines) + "\n"
