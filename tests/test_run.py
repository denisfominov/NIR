from datetime import datetime, timezone

import pytest

from backend.company.schema import CompanyProfile
from backend.eval import learned, run
from backend.eval.labels import add_to_label_file, read_rows, set_label
from backend.news.store import connect, regroup, save_items


def at(day, hour=12):
    return datetime(2026, 12, day, hour, tzinfo=timezone.utc)


def raw(id, title, day):
    t = at(day).isoformat()
    return {"id": id, "source_id": "tass", "source": "TASS", "country": "RU", "official": False,
            "url": f"https://tass.example/{id}", "title": title, "summary": "", "body": "", "has_text": False,
            "published_at": t, "fetched_at": t}


COMPANY = CompanyProfile.model_validate({
    "id": "fert", "name": "Тестагро", "size": "large", "okved": "20.15", "region": "Москва",
    "products": [{"value": "удобрения", "source": "s", "terms": ["фосфорные удобрения"]}],
    "sources": [{"id": "s", "title": "Отчет", "url": "https://example.org", "accessed": "2026-12-14"}],
})


@pytest.fixture
def setup(tmp_path, monkeypatch):
    db = tmp_path / "news.db"
    conn = connect(db)
    save_items(conn, [
        raw("n1", "Тестагро открыла новый завод", 15),
        raw("n2", "Цены на фосфорные удобрения выросли", 16),
        raw("n3", "Прогноз погоды на выходные", 17),
        raw("n4", "Тестагро отчиталась о продажах", 20),
    ])
    regroup(conn)
    conn.commit()
    monkeypatch.setattr(run, "SLICES", tmp_path / "slices")
    monkeypatch.setattr(run, "LABELS", tmp_path / "labels")
    monkeypatch.setattr(run, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(run, "load_profiles", lambda: {"fert": COMPANY})
    return db, tmp_path


def test_slice_pool_label_and_report(setup):
    db, root = setup
    assert run.make_slices(at(15, 0), at(19, 0), at(22, 0), db) == {"dev": 3, "test": 1}

    added = run.pool_set("dev", depth=10, db=db)
    rows = read_rows(root / "labels" / "dev" / "fert.csv")
    assert added == {"fert": 3} and sorted(r["news_id"] for r in rows) == ["n1", "n2", "n3"]
    assert run.pool_set("dev", depth=10, db=db) == {"fert": 0}

    path = root / "labels" / "dev" / "fert.csv"
    set_label(path, "n1", 2)
    set_label(path, "n2", 3)
    set_label(path, "n3", 0)
    text = run.report("dev", db).read_text(encoding="utf-8")
    assert "размеченных пар: 3" in text
    m3 = next(line for line in text.splitlines() if line.startswith("| M3 профиль"))
    m0 = next(line for line in text.splitlines() if line.startswith("| M0 свежесть"))
    # профиль ставит удобрения и компанию выше прогноза погоды, свежесть – наоборот
    assert float(m3.split("|")[2]) > float(m0.split("|")[2])
    assert "## Абляция" in text and "| M3 без name" in text and "LLM_BACKEND=off" in text
    assert "разность с M3 профиль (95% интервал) | p, Холм" in text and "называют часто" in text
    errors = run.errors("dev", db).read_text(encoding="utf-8")
    assert "## M0 свежесть" in errors and "шум, fert: Прогноз погоды на выходные" in errors


def test_report_with_model_adds_m4_and_link_stats(setup):
    db, root = setup
    run.make_slices(at(15, 0), at(19, 0), at(22, 0), db)

    class Model:
        model = "fake"

        def chat(self, messages):
            text = messages[1]["content"]
            if "фосфорные удобрения" in text.split("Новость:", 1)[1]:
                return '{"links": [{"fact": "p1", "quote": "фосфорные удобрения"}, {"fact": "p1", "quote": "нет"}]}'
            return '{"links": []}'

    assert run.pool_set("dev", db=db, client=Model()) == {"fert": 3}
    for news_id, grade in (("n1", 2), ("n2", 3), ("n3", 0)):
        set_label(root / "labels" / "dev" / "fert.csv", news_id, grade)
    text = run.report("dev", db, client=Model()).read_text(encoding="utf-8")
    m4 = next(line for line in text.splitlines() if line.startswith("| M4 связи LLM"))
    assert float(m4.split("|")[2]) > 0 and "| M4 без проверки цитат" in text
    assert "Модель: fake" in text and "| цитаты нет в тексте | 1 |" in text
    assert "продукт или сырье 1" in text and "| M3 и BM25 | 2 | 1 |" in text
    # время записано при построении пула: на ленту одна неделя, M4 спросил модель о каждом кандидате
    assert "## Время" in text and "| M4 связи LLM | " in text.split("## Время")[1]
    assert "| запрос мониторинга |" in text
    assert "Перерывы в сборе дольше 45 минут" in text


def test_metrics_are_averaged_per_company_before_the_interval():
    feeds = [("a", "w1"), ("a", "w2"), ("b", "w1")]
    assert run.per_company([1.0, 0.0, 1.0], feeds) == [0.5, 1.0]


def test_evaluate_skips_feeds_without_relevant_news():
    ranked = {"a": {"m": ["x", "y"]}, "b": {"m": ["z"]}, "c": {"m": ["w"]}}
    table = run.evaluate(ranked, {"a": {"x": 3}, "c": {"w": 0}})
    assert table["m"]["feeds"] == ["a"] and table["m"]["nDCG@10"] == [1.0]


def test_two_weeks_give_two_feeds_with_their_own_news(setup):
    db, root = setup
    run.make_slices(at(9, 0), at(23, 0), at(24, 0), db)
    items, start, end = run.load_set("dev", db)
    ranked = run.rankings(items, start, end, {"M3 профиль": run.METHODS["M3 профиль"]})
    assert ranked["fert", "2026-12-16"]["M3 профиль"] == ["n1"]
    assert ranked["fert", "2026-12-23"]["M3 профиль"] == ["n4", "n2"]
    judged = run.week_labels(items, start, end, {"fert": {"n1": 2, "n4": 3}})
    assert judged == {("fert", "2026-12-16"): {"n1": 2}, ("fert", "2026-12-23"): {"n4": 3}}


def test_cli_parses_commands(monkeypatch):
    calls = []
    monkeypatch.setattr(run, "make_slices", lambda *args: calls.append(args) or {"dev": 0, "test": 0})
    run.main(["slice", "--start", "2026-12-15", "--boundary", "2026-12-29", "--end", "2027-01-12"])
    assert calls[0][1] == datetime(2026, 12, 29, tzinfo=timezone.utc)


def test_headline_only_variant_does_not_see_article_text():
    items = [{**raw("a", "Рынок вырос", 16), "body": "Тестагро увеличила выпуск удобрений"},
             {**raw("b", "Прогноз погоды", 16), "body": ""}]
    full = run.by_profile()(COMPANY, items, at(17))
    assert full == ["a"]
    assert run.headline_only(run.by_profile())(COMPANY, items, at(17)) == []
    assert "M3 без текста статьи" in run.ablation()


def test_m5_is_trained_on_dev_only_for_test(setup):
    db, root = setup
    run.make_slices(at(15, 0), at(19, 0), at(22, 0), db)
    run.pool_set("dev", db=db)
    for news_id, grade in (("n1", 2), ("n2", 3), ("n3", 0)):
        set_label(root / "labels" / "dev" / "fert.csv", news_id, grade)
    X, y, groups = run.training_data(db)
    assert X.shape[0] == 3 and list(y) == [1, 1, 0] and groups == ["fert"] * 3
    # признаки при обучении те же, что при ранжировании: посчитаны по всему окну
    items, start, end = run.load_set("dev", db)
    assert (X == learned.features(COMPANY, items, end)[[0, 1, 2]]).all()
    assert run.train_m5("dev", db) is None          # на dev M5 не оценивается: он на нем обучен
    assert run.train_m5("test", db) is None         # одной компании мало для кросс-валидации по компаниям


def test_groups_split_companies_by_how_often_they_are_named():
    table = {"M": {"feeds": [("a", "w"), ("b", "w"), ("c", "w")], "nDCG@10": [0.9, 0.5, 0.1]}}
    text = run.format_groups(table, {"a": 10, "b": 4, "c": 1})
    assert "часто (компаний: 2, новостей с названием: 4–10)" in text and "| M | 0.700 | 0.100 |" in text
    # у половины компаний нет упоминаний: обе группы все равно не пустые
    zeros = run.format_groups(table, {"a": 0, "b": 0, "c": 5})
    assert "редко (компаний: 1, новостей с названием: 0–0)" in zeros


def test_m5_is_saved_and_reused_for_test(setup, monkeypatch, capsys):
    db, root = setup
    run.make_slices(at(15, 0), at(19, 0), at(22, 0), db)
    run.pool_set("dev", db=db)
    path = root / "labels" / "dev" / "fert.csv"
    for news_id, grade in (("n1", 2), ("n2", 3), ("n3", 0)):
        set_label(path, news_id, grade)
    trained = []
    monkeypatch.setattr(run.learned, "train", lambda X, y, groups: trained.append(len(y)) or "model")
    assert run.train_m5("test", db) == "model" and run.train_m5("test", db) == "model"
    assert trained == [3]                                   # второй раз модель взята из results/m5.pkl
    set_label(path, "n3", 1)
    assert run.train_m5("test", db) == "model" and "разметка dev изменилась" in capsys.readouterr().out


def test_m5_training_adds_news_outside_the_pool_as_unimportant(setup):
    db, root = setup
    run.make_slices(at(15, 0), at(19, 0), at(22, 0), db)
    path = root / "labels" / "dev" / "fert.csv"
    add_to_label_file(path, ["n1", "n2"])
    set_label(path, "n1", 2)
    set_label(path, "n2", 3)
    X, y, groups = run.training_data(db)
    assert list(y) == [1, 1, 0] and len(groups) == 3        # n3 вне пула добавлена с ответом «неважна»


def test_detectable_difference_is_computed_on_dev_and_reused_on_test(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "RESULTS", tmp_path)
    feeds = [(company, "w") for company in "abcd"]
    table = {run.REFERENCE: {"nDCG@10": [0.5, 0.6, 0.4, 0.7], "feeds": feeds},
             "M0 свежесть": {"nDCG@10": [0.3, 0.5, 0.4, 0.4], "feeds": feeds}}
    dev = run.detectable("dev", table)
    assert "с мощностью 80%" in dev and "M0 свежесть" in dev
    # на test число не пересчитывается по результатам test, а берется сохраненное по dev
    test = run.detectable("test", {run.REFERENCE: {"nDCG@10": [0.0] * 4, "feeds": feeds}})
    assert "на dev до test" in test and test.split(": ")[-1] == dev.split(": ")[-1]


def test_feedback_becomes_training_pairs(setup, monkeypatch):
    db, root = setup
    from backend import feedback
    votes_db, open_votes = root / "feedback.db", feedback.connect
    monkeypatch.setattr(feedback, "connect", lambda path=None: open_votes(votes_db))
    with feedback.connect() as conn:
        feedback.save(conn, "fert", "n2", 1, at(17), 72)        # отметка в ленте на 17.12, окно 14–17.12
        feedback.save(conn, "fert", "n4", -1, at(17), 72)       # n4 вышла позже окна: не попадает в обучение
        feedback.save(conn, "none", "n1", 1, at(17), 72)        # неизвестная компания пропускается
    X, y, groups = run.feedback_data(db)
    assert X.shape == (1, len(learned.FEATURES)) and list(y) == [1] and groups == ["fert"]
