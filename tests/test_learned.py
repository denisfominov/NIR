import numpy as np
import pytest

from backend.eval import m5
from backend.match import learned
from tests.test_dense import Words
from tests.test_run import COMPANY, at, raw


def test_features_describe_profile_evidence_age_and_sources():
    items = [{**raw("a", "Тестагро открыла завод", 16), "group_size": 3},
             {**raw("b", "Прогноз погоды", 16), "group_size": 1}]
    X = learned.features(COMPANY, items, at(17))
    assert X.shape == (2, len(learned.FEATURES))
    row = dict(zip(learned.FEATURES, X[0]))
    assert row["name"] == 1 and row["name в заголовке"] == 1 and row["term"] == 0
    assert row["возраст, ч (log)"] == pytest.approx(np.log1p(24))
    assert row["число лент (log)"] == pytest.approx(np.log(3))
    assert X[1, :10].sum() == 0


def test_features_of_chosen_news_need_only_their_vectors():
    items = [{**raw(name, title, 16), "group_size": 1} for name, title in
             [("a", "Тестагро открыла цех"), ("b", "Прогноз погоды"), ("c", "Сталь подорожала")]]
    words = Words()
    chosen = learned.features(COMPANY, items, at(17), words, [2, 0])
    assert (chosen == learned.features(COMPANY, items, at(17), Words())[[2, 0]]).all()
    assert len(words.texts) == 3 and not any("погоды" in text for text in words.texts)      # профиль и две новости


def synthetic(seed=0):
    """Важность зависит от первого признака, второй – шум. 6 компаний по 40 пар."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(240, len(learned.FEATURES)))
    y = (X[:, 0] + 0.3 * rng.normal(size=240) > 1).astype(int)
    return X, y, [f"c{i // 40}" for i in range(240)]


def test_training_picks_a_model_by_grouped_cross_validation():
    X, y, groups = synthetic()
    training = learned.train(X, y, groups)
    assert set(training.cv) == {"логистическая регрессия", "градиентный бустинг"}
    assert all(score > 0.7 for score in training.cv.values())
    assert training.pairs == 240 and training.positives == int(y.sum())
    if training.coefficients:
        assert max(training.coefficients, key=lambda name: abs(training.coefficients[name])) == learned.FEATURES[0]
    assert max(training.importance, key=training.importance.get) == learned.FEATURES[0]   # шумовые признаки ниже
    assert "Средняя точность" in learned.format_training(training)
    assert "Перестановочная важность" in learned.format_training(training)


def test_training_needs_both_classes():
    X, _, groups = synthetic()
    with pytest.raises(ValueError):
        learned.train(X, np.zeros(len(X), dtype=int), groups)


def test_ranker_orders_by_predicted_probability():
    items = [raw("a", "Прогноз погоды", 16), raw("b", "Тестагро открыла завод", 16), raw("c", "Будущее", 18)]

    class ByName:
        def predict_proba(self, X):
            p = X[:, learned.FEATURES.index("name")] * 0.9 + 0.05
            return np.column_stack([1 - p, p])

    assert learned.LearnedRanker(ByName())(COMPANY, items, at(17)) == ["b", "a"]


@pytest.mark.parametrize("fit, value", [(m5.fit_pairs, 0.1), (m5.fit_grades, 50)])
def test_variants_learn_the_order_of_grades(fit, value):
    """Оценка 0–3 растет с первым признаком, поэтому на новых компаниях обе модели ставят важные новости выше."""
    X, _, groups = synthetic()
    grades = np.digitize(X[:, 0], [0, 1, 1.7])
    new, _, _ = synthetic(seed=1)
    truth = np.digitize(new[:, 0], [0, 1, 1.7])
    model = fit(X, grades, groups, value)
    assert m5.mean_ndcg(learned.scores(model, new), truth, groups) > 0.9
    assert m5.mean_ndcg(-learned.scores(model, new), truth, groups) < 0.2


def test_pairs_are_compared_only_inside_one_company():
    """У второй компании все оценки равны, ее пар нет, хотя с первой она отличается."""
    X, _, _ = synthetic()
    with pytest.raises(ValueError):
        m5.fit_pairs(X[:4], np.array([1, 1, 0, 0]), ["a", "a", "b", "b"], 1.0)
