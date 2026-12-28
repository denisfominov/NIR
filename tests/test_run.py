import json
from datetime import datetime, timezone
from types import SimpleNamespace

import numpy as np
import pytest

from backend.company.schema import CompanyProfile
from backend.eval import judge, m5, report, run, sensitivity, speed
from backend.eval.labels import add_to_label_file, read_rows, set_label
from backend.eval.slice import load_set
from backend.match import learned
from backend.match.bm25 import by_bm25
from backend.news.store import connect, regroup, save_items
from backend.service import feed, feedback, training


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
    for folder in ("slices", "labels", "results"):
        monkeypatch.setattr(report, folder.upper(), tmp_path / folder)
    for module in (run, m5):
        monkeypatch.setattr(module, "load_profiles", lambda: {"fert": COMPANY})
    return db, tmp_path


def test_slice_pool_label_and_report(setup, capsys):
    db, root = setup
    assert run.make_slices(at(15, 0), at(19, 0), at(22, 0), db) == {"dev": 3, "test": 1}

    added = run.pool_set("dev", depth=10, db=db)
    rows = read_rows(root / "labels" / "dev" / "fert.csv")
    assert added == {"fert": 3} and sorted(r["news_id"] for r in rows) == ["n1", "n2", "n3"]
    assert run.pool_set("dev", depth=10, db=db) == {"fert": 0}

    # размеченная часть заморожена, неразмеченная нарезается заново
    assert run.make_slices(at(15, 0), at(16, 0), at(22, 0), db)["dev"] == 3

    path = root / "labels" / "dev" / "fert.csv"
    set_label(path, "n1", 2)
    set_label(path, "n2", 3)
    set_label(path, "n3", 0)
    run.save_runs("dev", db)
    text = report.write("dev").read_text(encoding="utf-8")
    assert "размеченных пар: 3" in text
    m3 = next(line for line in text.splitlines() if line.startswith("| M3 профиль"))
    m0 = next(line for line in text.splitlines() if line.startswith("| M0 свежесть"))
    # профиль ставит удобрения и компанию выше прогноза погоды, свежесть – наоборот
    assert float(m3.split("|")[2]) > float(m0.split("|")[2])
    assert "## Абляция" in text and "| M3 без названия компании" in text and "LLM_BACKEND=off" in text
    assert "разность с M3 профиль (95% интервал) | p, Холм" in text and "называют часто" in text
    errors = report.errors("dev").read_text(encoding="utf-8")
    assert "## M0 свежесть" in errors and "шум, fert: Прогноз погоды на выходные" in errors
    # обе новости с оценками 2 и 3 M3 поставил в десятку, в одной из них компания не названа
    assert "| 2 из 2 |" in m3 and "Компания не названа в 1 из 2 важных новостей (50%)" in text

    # отчет пересчитывается по файлам репозитория, база новостей для этого не нужна
    db.unlink()
    run.main(["report", "--set", "dev", "--from-runs"])
    assert capsys.readouterr().out.endswith(text + "\n")


class Model:
    model = "fake"

    def chat(self, messages):
        text = messages[1]["content"]
        if "Новости:" in text:              # прямой выбор: весь список одним запросом
            return '{"news": [1]}'
        if "фосфорные удобрения" in text.split("Новость:", 1)[1]:
            return '{"links": [{"fact": "p1", "quote": "фосфорные удобрения"}, {"fact": "p1", "quote": "нет"}]}'
        return '{"links": []}'


def test_report_with_model_adds_m4_and_link_stats(setup):
    db, root = setup
    run.make_slices(at(15, 0), at(19, 0), at(22, 0), db)

    assert run.pool_set("dev", db=db, client=Model()) == {"fert": 3}
    for news_id, grade in (("n1", 2), ("n2", 3), ("n3", 0)):
        set_label(root / "labels" / "dev" / "fert.csv", news_id, grade)
    run.save_runs("dev", db, client=Model())
    text = report.write("dev").read_text(encoding="utf-8")
    m4 = next(line for line in text.splitlines() if line.startswith("| M4 связи LLM"))
    assert float(m4.split("|")[2]) > 0 and "| M4 без проверки цитат" in text and "| прямой выбор LLM |" in text
    assert "Модель: fake" in text and "| цитаты нет в тексте | 1 |" in text
    assert "продукт или сырье 1" in text and "| M3 и BM25 | 2 | 1 |" in text
    assert "| запрос мониторинга |" in text
    assert "Перерывы в сборе дольше 45 минут" in text


def test_speed_is_measured_for_service_methods_and_model(setup, monkeypatch):
    db, _ = setup
    run.make_slices(at(15, 0), at(19, 0), at(22, 0), db)
    for module in (speed, feed):
        monkeypatch.setattr(module, "connect", lambda: connect(db))
    monkeypatch.setattr(speed, "load_profiles", lambda: {"fert": COMPANY})
    monkeypatch.setattr(speed, "make_client", lambda: SimpleNamespace(client=Model(), model="fake"))
    monkeypatch.setattr(speed.dense, "make_embedder", lambda: None)
    text = speed.measure(requests=2, db=db)
    assert "| лента за 3 дня, новостей 2 |" in text and "| M3 профиль |" in text
    assert "| M4, связи одной новости |" in text and "глубина 20 – 2 запросов" in text


def test_pool_takes_first_news_of_methods_and_of_ablation(setup, monkeypatch):
    db, root = setup
    run.make_slices(at(15, 0), at(19, 0), at(22, 0), db)
    monkeypatch.setattr(run, "METHODS", {"метод": lambda company, items, now, k: ["n1", "n2"][:k]})
    monkeypatch.setattr(run, "ablation", lambda client: {"вариант": lambda company, items, now, k: ["n3"]})
    assert run.pool_set("dev", depth=1, db=db) == {"fert": 2}
    assert {row["news_id"] for row in read_rows(root / "labels" / "dev" / "fert.csv")} == {"n1", "n3"}


def test_metrics_are_averaged_per_company_before_the_interval():
    feeds = [("a", "w1"), ("a", "w2"), ("b", "w1")]
    assert report.per_company([1.0, 0.0, 1.0], feeds) == [0.5, 1.0]


def test_evaluate_skips_feeds_without_relevant_news():
    ranked = {"a": {"m": ["x", "y"]}, "b": {"m": ["z"]}, "c": {"m": ["w"]}}
    table = report.evaluate(ranked, {"a": {"x": 3}, "c": {"w": 0}})
    assert table["m"]["feeds"] == ["a"] and table["m"]["nDCG@10"] == [1.0]


def test_other_gains_change_only_the_weight_of_grades():
    runs = {"methods": {("a", "2026-12-18"): {"M1 BM25": ["x", "y"], "M4 связи LLM": ["y", "x"]}}}
    text = report.format_gains(runs, {("a", "2026-12-18"): {"x": 1, "y": 3}})
    assert "| M1 BM25 | 0.710 | 1.000 |" in text                      # выигрыш 1 и 7, потом 1 и 1 (в таблице 0.797)
    assert "| M4 связи LLM | 1.000 | 1.000 |" in text
    assert "| разность M4 связи LLM и M1 BM25 | +0.290" in text and "M3 профиль" not in text


def test_two_weeks_give_two_feeds_with_their_own_news(setup):
    db, root = setup
    run.make_slices(at(9, 0), at(23, 0), at(24, 0), db)
    items, start, end = load_set(root / "slices" / "dev.json", db)
    ranked = run.rankings(items, start, end, {"M3 профиль": run.METHODS["M3 профиль"]})
    assert ranked["fert", "2026-12-16"]["M3 профиль"] == ["n1"]
    assert ranked["fert", "2026-12-23"]["M3 профиль"] == ["n4", "n2"]
    judged = report.week_labels(items, start, end, {"fert": {"n1": 2, "n4": 3}})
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


def test_m5_is_trained_on_dev_only_for_test(setup, monkeypatch):
    db, root = setup
    run.make_slices(at(15, 0), at(19, 0), at(22, 0), db)
    run.pool_set("dev", db=db)
    for news_id, grade in (("n1", 2), ("n2", 3), ("n3", 0)):
        set_label(root / "labels" / "dev" / "fert.csv", news_id, grade)
    X, y, groups = m5.training_data(db)
    assert X.shape[0] == 3 and list(y) == [1, 1, 0] and groups == ["fert"] * 3
    # признаки при обучении те же, что при ранжировании: посчитаны по всему окну
    items, start, end = load_set(root / "slices" / "dev.json", db)
    assert (X == learned.features(COMPANY, items, end)[[0, 1, 2]]).all()
    assert m5.trained(db) is None                   # одной компании мало для кросс-валидации по компаниям
    monkeypatch.setattr(m5, "trained", lambda *args: pytest.fail("M5 обучен на dev и там не оценивается"))
    run.pool_set("dev", db=db)


def test_groups_split_companies_by_how_often_they_are_named():
    table = {"M": {"feeds": [("a", "w"), ("b", "w"), ("c", "w")], "nDCG@10": [0.9, 0.5, 0.1]}}
    text = report.format_groups(table, {"a": 10, "b": 4, "c": 1})
    assert "часто (компаний: 2, новостей с названием: 4–10)" in text and "| M | 0.700 | 0.100 |" in text
    # у половины компаний нет упоминаний: обе группы все равно не пустые
    zeros = report.format_groups(table, {"a": 0, "b": 0, "c": 5})
    assert "редко (компаний: 1, новостей с названием: 0–0)" in zeros


def test_m5_is_saved_and_reused_for_test(setup, monkeypatch, capsys):
    db, root = setup
    run.make_slices(at(15, 0), at(19, 0), at(22, 0), db)
    run.pool_set("dev", db=db)
    path = root / "labels" / "dev" / "fert.csv"
    for news_id, grade in (("n1", 2), ("n2", 3), ("n3", 0)):
        set_label(path, news_id, grade)
    trained = []
    monkeypatch.setattr(learned, "train", lambda X, y, groups: trained.append(len(y)) or "model")
    assert m5.trained(db) == "model" and m5.trained(db) == "model"
    assert trained == [3]                                   # второй раз модель взята из results/m5.pkl
    (X, y, groups), saved = m5.training_data(db), m5.saved_data()       # та же выборка лежит в файле репозитория
    assert np.allclose(X, saved[0], atol=1e-5) and list(y) == list(saved[1]) and groups == saved[2]
    set_label(path, "n3", 1)
    assert m5.trained(db) == "model" and "разметка dev изменилась" in capsys.readouterr().out


def test_m5_training_adds_news_outside_the_pool_as_unimportant(setup):
    db, root = setup
    run.make_slices(at(15, 0), at(19, 0), at(22, 0), db)
    path = root / "labels" / "dev" / "fert.csv"
    add_to_label_file(path, ["n1", "n2"])
    set_label(path, "n1", 2)
    set_label(path, "n2", 3)
    X, y, groups = m5.training_data(db)
    assert list(y) == [1, 1, 0] and len(groups) == 3        # n3 вне пула добавлена с ответом «неважна»


def test_detectable_difference_is_computed_on_dev_and_reused_on_test(tmp_path, monkeypatch):
    monkeypatch.setattr(report, "RESULTS", tmp_path)
    feeds = [(company, "w") for company in "abcd"]
    table = {report.REFERENCE: {"nDCG@10": [0.5, 0.6, 0.4, 0.7], "feeds": feeds},
             "M0 свежесть": {"nDCG@10": [0.3, 0.5, 0.4, 0.4], "feeds": feeds}}
    dev = report.detectable("dev", table)
    assert "с мощностью 80%" in dev and "M0 свежесть" in dev
    # на test число не пересчитывается по результатам test, а берется сохраненное по dev
    test = report.detectable("test", {report.REFERENCE: {"nDCG@10": [0.0] * 4, "feeds": feeds}})
    assert "на dev до test" in test and test.split(": ")[-1] == dev.split(": ")[-1]


def test_marks_become_training_rows(setup, monkeypatch):
    db, root = setup
    marks_db, open_marks = root / "feedback.db", feedback.connect
    monkeypatch.setattr(feedback, "connect", lambda path=None: open_marks(marks_db))
    monkeypatch.setattr(training.store, "profiles", lambda: {"fert": COMPANY})
    with feedback.connect() as conn:
        feedback.save(conn, "fert", "n2", "useful", [], at(17), 72)      # лента на 17.12, окно 14–17.12
        feedback.save(conn, "fert", "n1", "medium", [], at(17), 72)
        feedback.save(conn, "fert", "n4", "useless", [], at(17), 72)     # вышла позже окна: не попадает в обучение
        feedback.save(conn, "none", "n1", "useful", [], at(17), 72)      # неизвестная компания пропускается
    X, y, groups = training.feedback_data(db)
    assert X.shape == (4, len(learned.FEATURES)) and groups == ["fert"] * 4
    assert sorted([sum(y[:2]), sum(y[2:])]) == [1, 2]                    # «средне» – одна строка из двух важная


def test_agreement_of_judge_and_human(setup):
    db, root = setup
    run.make_slices(at(15, 0), at(19, 0), at(22, 0), db)
    for folder, grades in (("dev", (3, 1, 0)), ("dev-check", (3, 1, 2))):
        path = root / "labels" / folder / "fert.csv"
        add_to_label_file(path, ["n1", "n2", "n3"])
        for news_id, grade in zip(("n1", "n2", "n3"), grades):
            set_label(path, news_id, grade, "модель: про завод" if folder == "dev" else "")
    set_label(path, "n1", 3, "это сама компания")
    set_label(path, "n3", 2, "покупатель\nкомпании")
    report.RESULTS.mkdir(exist_ok=True)
    runs = {"methods": {"fert/2026-12-19": {"M3 профиль": "n1 n2", "M1 BM25": "n3 n4"}}, "ablation": {}, "named": {}}
    (report.RESULTS / "dev-runs.json").write_text(json.dumps(runs), encoding="utf-8")
    text = report.agreement("dev").read_text(encoding="utf-8")
    assert "Пар: 3, компаний: 1." in text and "совпали у 67% пар" in text and "| 0 | 0 | 0 | 1 | 0 |" in text
    assert text.count("- fert, судья") == 1 and "- fert, судья 0, человек 2: " in text
    assert "| M3 профиль | 2 | 2.00 | 2.00 |" in text and "| M1 BM25 | 1 | 2.00 | 0.00 |" in text
    notes = text[text.index("Заметки человека:"):]   # первой идет пара, где оценки разошлись; пара без заметки не идет
    assert notes.index("человек: покупатель компании") < notes.index("человек: это сама компания")
    assert notes.count("судья: про завод") == 2 and "место в десятках: M1 BM25 – 1" in notes
    add_to_label_file(path, ["n4"])
    for name in ("dev", "test"):                     # человек оценил не все пары или еще не начинал
        with pytest.raises(SystemExit):
            run.main(["agreement", "--set", name])
    assert (report.RESULTS / "dev-agreement.md").read_text(encoding="utf-8") == text


def test_other_database_does_not_overwrite_results(setup, tmp_path):
    db, root = setup
    run.make_slices(at(15, 0), at(19, 0), at(22, 0), db)
    run.pool_set("dev", db=db)
    before = {path: path.read_bytes() for path in root.rglob("*") if path.is_file() and path != db}
    for command in (run.save_runs, run.pool_set, run.judge_labels, sensitivity.analyse):
        with pytest.raises(SystemExit, match="в базе нет.*--set dev --from-runs"):
            command("dev", db=tmp_path / "empty.db")
    assert all(path.read_bytes() == text for path, text in before.items())
    assert not (report.RESULTS / "dev-runs.json").exists() and not (report.RESULTS / "dev-sensitivity.md").exists()


def test_second_judge_is_compared_with_the_first(setup, monkeypatch):
    db, root = setup
    run.make_slices(at(15, 0), at(19, 0), at(22, 0), db)
    run.pool_set("dev", db=db)
    run.save_runs("dev", db)
    monkeypatch.setattr(judge, "load_profiles", lambda: {"fert": COMPANY})

    class Judge:
        def __init__(self, grades):
            self.grades = grades

        def chat(self, messages):
            news = messages[1]["content"].split("Новость:", 1)[1]
            return json.dumps({"why": "", "grade": next(g for word, g in self.grades.items() if word in news)})

    run.judge_labels("dev", db, Judge({"завод": 3, "удобрения": 2, "погоды": 0}))
    assert "Вторая модель" not in report.write("dev").read_text(encoding="utf-8")
    assert "check" not in run.judge_labels("dev", db, Judge({"завод": 2, "удобрения": 1, "погоды": 0}), second=True)
    # оценки второй модели лежат отдельно, и основная таблица от них не меняется
    assert not (root / "labels" / "second" / "dev-check").exists()
    text = report.write("dev").read_text(encoding="utf-8")
    assert "Пар с оценками обеих моделей: 3" in text and "у первой модели 2, у второй 1, общих 1" in text
    assert "оценки совпали у 33%" in text


def test_service_model_learns_from_saved_dev_rows(tmp_path, monkeypatch):
    monkeypatch.setattr(report, "RESULTS", tmp_path)
    monkeypatch.setattr(training, "model_path", lambda: tmp_path / "m5-service.pkl")
    monkeypatch.setattr(training, "feedback_data", lambda db, embedder: (np.ones((2, len(learned.FEATURES))),
                                                                         np.array([1, 0]), ["fert"] * 2))
    monkeypatch.setattr(learned, "train", lambda X, y, groups: (X, list(y), groups))
    with pytest.raises(ValueError, match="eval.run train"):
        training.train()
    m5.save_data(np.full((3, len(learned.FEATURES)), 0.5), np.array([1, 0, 0]), ["mine"] * 3)
    (X, y, groups), marks = training.train(embedder=object())
    assert marks == 1 and y == [1, 0, 0, 1, 0] and groups == ["mine"] * 3 + ["fert"] * 2
    (without, _, _), _ = training.train()                                # модели эмбеддингов нет: признак M2 обнулен
    column = learned.FEATURES.index("близость M2")
    assert X[0, column] == 0.5 and without[0, column] == 0 and without[0, column - 1] == 0.5


def test_sensitivity_reuses_evidence_and_keeps_the_base_order(setup, monkeypatch):
    db, root = setup
    monkeypatch.setattr(sensitivity, "random_weights", lambda: [sensitivity.Weights(name=0.1), sensitivity.Weights()])
    run.make_slices(at(15, 0), at(19, 0), at(22, 0), db)
    run.pool_set("dev", db=db)
    for news_id, grade in (("n1", 1), ("n2", 3), ("n3", 0)):
        set_label(root / "labels" / "dev" / "fert.csv", news_id, grade)
    items, start, end = load_set(root / "slices" / "dev.json", db)
    reweighted = sensitivity.Reweighted(sensitivity.by_rules)
    assert reweighted()(COMPANY, items, end) == run.by_profile()(COMPANY, items, end)
    # без веса имени новость о компании опускается ниже новости о ее продукте
    assert reweighted(sensitivity.Weights(name=0.1))(COMPANY, items, end) == ["n2", "n1"]
    # BM25 с обычными параметрами – тот же M1, а перебор не меняет общий индекс слов
    assert sensitivity.lexical(k1=2.5, b=0)(COMPANY, items, end)
    assert sensitivity.lexical()(COMPANY, items, end) == by_bm25(COMPANY, items, end)
    (root / "results").mkdir(exist_ok=True)
    text = sensitivity.analyse("dev", db).read_text(encoding="utf-8")
    assert "| базовые веса |" in text and "случайных наборов: 2" in text and "Глубина M4" not in text
    assert "| k1 | b = 0 |" in text and "С множителем свежести" in text


def test_sensitivity_of_model_reuses_its_links(setup, monkeypatch):
    db, root = setup
    monkeypatch.setattr(sensitivity, "random_weights", lambda: [sensitivity.Weights(name=0.1), sensitivity.Weights()])
    run.make_slices(at(15, 0), at(19, 0), at(22, 0), db)
    client = Model()
    run.pool_set("dev", db=db, client=client)
    for news_id, grade in (("n1", 1), ("n2", 3), ("n3", 0)):
        set_label(root / "labels" / "dev" / "fert.csv", news_id, grade)
    run.save_runs("dev", db, client=client)
    text = sensitivity.analyse("dev", db, client).read_text(encoding="utf-8")
    base = next(line for line in text.splitlines() if line.startswith("| базовые веса |")).split("|")[2:-1]
    table = report.evaluate(report.read_runs("dev")["methods"], report.read_labeled("dev")[1])
    assert [float(base[0]), float(base[2])] == [round(table[method]["nDCG@10"][0], 3)
                                                for method in (report.REFERENCE, report.LLM_METHOD)]
    assert "## Глубина M4" in text and "| 30 | 2.0 |" in text        # M3 и BM25 нашли n1 и n2
