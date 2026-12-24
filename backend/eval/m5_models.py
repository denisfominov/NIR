"""Какая модель подошла бы для M5: сравнение на dev, компании обучения и проверки не пересекаются.

    uv run python -m backend.eval.m5_models

Модели из курса машинного обучения учатся на тех же 16 признаках M5, параметр каждой подбирается по nDCG@10 на
отложенных компаниях обучающей части (вложенная кросс-валидация). Внешнее деление на 6 частей по компаниям повторяется
три раза, каждая модель ранжирует все новости окна отложенной компании. Первая строка – процедура обучения основной M5
без изменений (`learned.train`). Таблица пишется в `results/dev-m5-models.md`.
"""

import numpy as np
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GroupKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVR

from backend.company.load import load_profiles
from backend.eval import labels, m5, metrics, report
from backend.eval.slice import load_set, weeks
from backend.match import dense, learned

SPLITS, REPEATS = 6, 3
BALANCED = {"class_weight": "balanced"}


def on_importance(make):
    """Модель учится отличать важные новости (оценка 2–3) от остальных."""
    return lambda X, grades, groups, value: make(value).fit(X, grades >= metrics.RELEVANT_FROM)


def on_grades(make):
    """Модель предсказывает саму оценку 0–3."""
    return lambda X, grades, groups, value: make(value).fit(X, grades)


def scaled(*steps):
    return make_pipeline(StandardScaler(), *steps)


MODELS = {
    "логистическая регрессия, L2": (on_importance(lambda C: scaled(LogisticRegression(C=C, max_iter=2000, **BALANCED))),
                                    [1e-3, 1e-2, 0.1, 1]),
    "логистическая регрессия, L1": (on_importance(lambda C: scaled(LogisticRegression(
        C=C, l1_ratio=1, solver="liblinear", max_iter=2000, **BALANCED))), [3e-3, 1e-2, 0.1, 1]),
    "L2 с произведениями признаков": (on_importance(lambda C: scaled(
        PolynomialFeatures(2, interaction_only=True, include_bias=False), StandardScaler(),
        LogisticRegression(C=C, max_iter=2000, **BALANCED))), [1e-4, 1e-3, 1e-2]),
    "наивный Байес": (on_importance(lambda smoothing: GaussianNB(var_smoothing=smoothing)), [1e-9, 1e-3, 0.1]),
    "случайный лес": (on_importance(lambda leaf: RandomForestClassifier(200, min_samples_leaf=leaf, random_state=0,
                                                                        **BALANCED)), [3, 10, 30]),
    "градиентный бустинг": (on_importance(lambda trees: HistGradientBoostingClassifier(
        max_depth=3, learning_rate=0.05, max_iter=trees, random_state=0, **BALANCED)), [50, 200]),
    "ridge по оценке 0–3": (on_grades(lambda alpha: scaled(Ridge(alpha=alpha))), [1, 10, 100, 1000]),
    "SVM с ядром RBF по оценке 0–3": (on_grades(lambda C: scaled(SVR(C=C))), [0.01, 0.1, 1]),
    "бустинг по оценке 0–3": (m5.fit_grades, m5.TREES),
    "обучение порядку пар": (m5.fit_pairs, [1e-3, 1e-2, 0.1, 1]),
}
MAIN = "M5: процедура обучения целиком"


def held_out(name: str, data, feeds: dict, seed: int, fold: int) -> dict[str, float]:
    """nDCG@10 отложенных компаний одной части."""
    X, grades, groups = data
    names = np.asarray(groups)
    split = GroupKFold(SPLITS, shuffle=True, random_state=seed).split(X, grades, names)
    train_part, test_part = list(split)[fold]
    X, grades, groups = X[train_part], grades[train_part], names[train_part]
    if name == MAIN:
        model = learned.train(X, (grades >= metrics.RELEVANT_FROM).astype(int), list(groups)).model
    else:
        model = m5.search(*MODELS[name], X, grades, groups)[0]
    return {cid: m5.mean_ndcg(learned.scores(model, feeds[cid][0]), feeds[cid][1], [cid] * len(feeds[cid][1]))
            for cid in dict.fromkeys(names[test_part])}


def windows(embedder) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Признаки и оценки всех новостей окна dev по компаниям, новость вне пула считается неважной."""
    items, start, end = load_set(report.SLICES / "dev.json")
    judged = report.week_labels(items, start, end, {path.stem: labels.read_labels(path)
                                                    for path in sorted((report.LABELS / "dev").glob("*.csv"))})
    (first, last), = weeks(start, end)
    items = [item for item in items if first.isoformat() <= item["published_at"] < last.isoformat()]
    items.sort(key=lambda item: item["published_at"], reverse=True)             # при равном балле выше свежая новость
    feeds = {cid: (learned.features(company, items, last, embedder),
                   np.array([judged.get((cid, f"{last:%Y-%m-%d}"), {}).get(item["id"], 0) for item in items]))
             for cid, company in load_profiles().items()}
    return {cid: feed for cid, feed in feeds.items() if feed[1].any()}


def main() -> None:
    embedder = dense.make_embedder()
    data, feeds = m5.training_data(embedder=embedder, graded=True), windows(embedder)
    jobs = [(name, seed, fold) for name in (MAIN, *MODELS) for seed in range(REPEATS) for fold in range(SPLITS)]
    parts = Parallel(n_jobs=6)(delayed(held_out)(name, data, feeds, seed, fold) for name, seed, fold in jobs)
    found = {name: {cid: [] for cid in feeds} for name, _, _ in jobs}
    for (name, _, _), part in zip(jobs, parts):
        for cid, value in part.items():
            if cid in feeds:
                found[name][cid].append(value)
    quality = {name: np.array([np.mean(by_company[cid]) for cid in feeds]) for name, by_company in found.items()}
    lines = ["# M5: какая модель подошла бы на dev", "",
             f"Компаний: {len(feeds)}. Деление на {SPLITS} частей по компаниям повторено {REPEATS} раза, внутри "
             "обучающей части так же подобран параметр модели. Моделей проверено несколько на одних и тех же важных "
             "новостях, поэтому лучшая строка завышена, а p приведены без поправки.", "",
             "| Модель | nDCG@10 | разность с M5 (95% интервал) | p |", "|---|---|---|---|"]
    for name, values in sorted(quality.items(), key=lambda pair: pair[1].mean()):
        versus = "– | –"
        if name != MAIN:
            diff, low, high = metrics.paired_bootstrap_difference(values, quality[MAIN])
            versus = (f"{diff:+.3f} ({low:+.3f}…{high:+.3f}) | "
                      f"{metrics.paired_permutation_test(values, quality[MAIN]):.3f}")
        lines.append(f"| {name} | {values.mean():.3f} | {versus} |")
    path = report.RESULTS / "dev-m5-models.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
