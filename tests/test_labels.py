import pytest

from backend.eval.labels import add_to_label_file, cohen_kappa, pool, read_labels, read_rows, set_label


def test_pool_is_union_of_top_k_in_repeatable_order():
    rankings = {"m0": ["a", "b", "c"], "m1": ["c", "d", "e"]}
    pooled = pool(rankings, depth=2, seed="steel")
    assert sorted(pooled) == ["a", "b", "c", "d"]
    assert pool(rankings, depth=2, seed="steel") == pooled
    assert pool({"m": list("abcdefgh")}, depth=8, seed="x") != pool({"m": list("abcdefgh")}, depth=8, seed="y")


def test_label_file_keeps_grades_when_pool_grows(tmp_path):
    path = tmp_path / "dev" / "steel.csv"
    assert add_to_label_file(path, ["a", "b"]) == 2
    set_label(path, "a", 3, "прямо о компании")
    assert add_to_label_file(path, ["b", "c"]) == 1
    assert [row["news_id"] for row in read_rows(path)] == ["a", "b", "c"]
    assert read_labels(path) == {"a": 3}


def test_grades_outside_scale_are_rejected(tmp_path):
    path = tmp_path / "steel.csv"
    add_to_label_file(path, ["a"])
    with pytest.raises(ValueError):
        set_label(path, "a", 4)
    with pytest.raises(KeyError):
        set_label(path, "z", 1)
    path.write_text("news_id,grade,note\na,5,\n", encoding="utf-8")
    with pytest.raises(ValueError):
        read_labels(path)


def test_missing_file_has_no_labels(tmp_path):
    assert read_labels(tmp_path / "none.csv") == {}


def test_kappa_full_agreement_and_chance():
    assert cohen_kappa([0, 1, 2, 3], [0, 1, 2, 3]) == pytest.approx(1.0)
    assert cohen_kappa([2, 2], [2, 2]) == 1.0
    # без весов: согласие 2 из 4, случайное 0,5, поэтому каппа 0
    assert cohen_kappa([0, 0, 1, 1], [0, 1, 0, 1], quadratic=False) == pytest.approx(0.0)


def test_quadratic_kappa_punishes_far_disagreement_more():
    near = cohen_kappa([0, 1, 2, 3, 3], [0, 1, 2, 2, 3])
    far = cohen_kappa([0, 1, 2, 3, 3], [0, 1, 2, 0, 3])
    assert near > far


def test_kappa_needs_paired_labels():
    with pytest.raises(ValueError):
        cohen_kappa([1], [1, 2])


def test_file_saved_in_excel_keeps_its_grades(tmp_path):
    path = tmp_path / "lenta.csv"
    path.write_text("news_id,grade,note\na,2,\n", encoding="utf-8-sig")       # Excel ставит в начало файла BOM
    assert read_labels(path) == {"a": 2}
