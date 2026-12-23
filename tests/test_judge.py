import json

from fastapi.testclient import TestClient

from backend.eval import judge, label_app, labels
from backend.news.store import connect, save_items
from tests.test_label_app import COMPANY


class FakeJudge:
    """Отвечает оценкой по заголовку: «Новость c» – 3, остальные – 1, «Новость d» – ответ без оценки."""

    def __init__(self):
        self.seen = []

    def chat(self, messages):
        self.seen.append(messages[1]["content"])
        if "Новость d" in messages[1]["content"]:
            return '{"why": "не знаю"}'
        return json.dumps({"why": "пояснение", "grade": 3 if "Новость c" in messages[1]["content"] else 1})


def news_db(tmp_path, ids):
    conn = connect(tmp_path / "news.db")
    t = "2026-12-15T12:00:00+00:00"
    save_items(conn, [{"id": i, "source_id": "tass", "source": "TASS", "country": "RU", "official": False,
                       "url": f"https://tass.example/{i}", "title": f"Новость {i}", "summary": "Анонс",
                       "body": "", "has_text": False, "published_at": t, "fetched_at": t} for i in ids])
    conn.commit()
    return conn


def test_grade_reads_answer_and_rejects_grade_outside_scale():
    fake = FakeJudge()
    assert judge.grade(fake, COMPANY, {"title": "Новость c"}, "15.12–18.12") == (3, "пояснение")
    assert "фосфорные удобрения" in fake.seen[0] and "15.12–18.12" in fake.seen[0]
    assert judge.grade(fake, COMPANY, {"title": "Новость d"}) == (None, "")

    class Five:
        def chat(self, messages):
            return '{"grade": 5}'
    assert judge.grade(Five(), COMPANY, {"title": "x"}) == (None, "")


def test_judge_labels_set_and_keeps_human_grades_in_check_sample(tmp_path, monkeypatch):
    ids = ["a", "b", "c", "d", "e", "f"]
    conn = news_db(tmp_path, ids)
    folder = tmp_path / "labels" / "dev"
    labels.add_to_label_file(folder / "fert.csv", ids)
    labels.set_label(folder / "fert.csv", "a", 2)  # человек успел разметить одну пару
    monkeypatch.setattr(judge, "load_profiles", lambda: {"fert": COMPANY})

    stats = judge.judge_set(folder, FakeJudge(), conn)

    assert stats == {"pairs": 6, "graded": 5, "failed": 1, "missing": 0}
    graded = labels.read_rows(folder / "fert.csv")
    assert all(row["note"].startswith(judge.MODEL_NOTE) for row in graded if row["grade"])
    assert labels.read_labels(folder / "fert.csv")["c"] == 3 and "d" not in labels.read_labels(folder / "fert.csv")
    check = labels.read_rows(tmp_path / "labels" / "dev-check" / "fert.csv")
    assert len(check) == judge.CHECK_PER_COMPANY
    assert check[0] == {"news_id": "a", "grade": "2", "note": ""}
    assert all(row["grade"] == "" for row in check[1:])
    # повторный запуск не меняет выборку
    assert judge.make_check(folder) == judge.CHECK_PER_COMPANY
    assert labels.read_rows(tmp_path / "labels" / "dev-check" / "fert.csv") == check


def test_agreement_with_check_and_label_page_shows_only_check(tmp_path, monkeypatch):
    folder = tmp_path / "labels" / "dev"
    labels.add_to_label_file(folder / "fert.csv", ["a", "b"])
    for news_id, grade in (("a", 1), ("b", 3)):
        labels.set_label(folder / "fert.csv", news_id, grade, judge.MODEL_NOTE + "x")
    labels.add_to_label_file(tmp_path / "labels" / "dev-check" / "fert.csv", ["a", "b"])
    labels.set_label(tmp_path / "labels" / "dev-check" / "fert.csv", "a", 1)
    labels.set_label(tmp_path / "labels" / "dev-check" / "fert.csv", "b", 2)
    found = labels.agreement(folder, "check")
    assert found["pairs"] == 2 and found["same"] == 0.5

    monkeypatch.setattr(label_app, "LABELS", tmp_path / "labels")
    progress = TestClient(label_app.app).get("/api/progress").json()
    assert [row["set"] for row in progress] == ["dev-check"]
