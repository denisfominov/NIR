import json
import os
import pickle
import threading
import time
from contextlib import closing
from datetime import datetime, timedelta, timezone
from io import BytesIO
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
from docx import Document
from fastapi.testclient import TestClient

from backend import main
from backend.company import store, wiki
from backend.company.schema import CompanyProfile
from backend.config import get_settings
from backend.eval import report
from backend.match.score import Evidence
from backend.news import collect
from backend.news.sources import SOURCES
from backend.news.store import connect, regroup, save_items
from backend.service import feed, feedback, jobs, shown, training

COMPANY = CompanyProfile.model_validate({
    "id": "fert", "name": "Тестагро", "size": "large", "okved": "20.15", "region": "Москва",
    "products": [{"value": "фосфорные удобрения", "source": "s", "terms": ["фосфорные удобрения"]}],
    "sources": [{"id": "s", "title": "Отчет", "url": "https://example.org", "accessed": "2026-12-14"}],
})


def add_news(news):
    """Записи (id, лента, заголовок, сколько часов назад вышла) в базе новостей теста."""
    now = datetime.now(timezone.utc)
    conn = connect()
    save_items(conn, [{"id": i, "source_id": source.lower(), "source": source, "country": "RU", "official": False,
                       "url": f"https://{source.lower()}.example/{i}", "title": title, "summary": "", "body": "",
                       "has_text": False, "published_at": (now - timedelta(hours=h)).isoformat(),
                       "fetched_at": now.isoformat()} for i, source, title, h in news])
    regroup(conn)
    conn.commit()


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("NEWS_DB_PATH", str(tmp_path / "news.db"))
    monkeypatch.setenv("LLM_BACKEND", "off")
    get_settings.cache_clear()
    from_files = store.load_profiles                  # исходный профиль один, правки пользователя – из файлов
    monkeypatch.setattr(store, "load_profiles", lambda folder=None: from_files(folder) if folder else {"fert": COMPANY})
    monkeypatch.setattr(report, "RESULTS", tmp_path)
    monkeypatch.setattr(jobs, "WAIT", 0.0)
    monkeypatch.setattr(main, "KEEP", -1)                     # тесты меняют новости и сразу смотрят ленту
    monkeypatch.setattr(wiki, "card", lambda name: {})        # тесты в сеть не ходят
    jobs.JOBS.clear()
    add_news([("a", "TASS", "Тестагро открыла завод", 2), ("b", "TASS", "Цены на фосфорные удобрения выросли", 5),
              ("c", "TASS", "Прогноз погоды", 1), ("d", "TASS", "Тестагро отчиталась", 24 * 10)])
    yield TestClient(main.app)
    get_settings.cache_clear()


def ids(client, **params):
    return [news["id"] for news in client.get("/api/feed/fert", params=params).json()["news"]]


def test_companies_and_pages(client):
    assert client.get("/api/companies").json() == [{"id": "fert", "name": "Тестагро", "inn": None,
                                                   "industry": "Химия, фармацевтика и медицина"}]
    for page in ("/", "/feed.html", "/company.html", "/help.html"):
        response = client.get(page)
        assert "Новости для компании" in response.text and response.headers["cache-control"] == "no-cache"
    assert client.get("/favicon.ico").headers["content-type"] == "image/png"


def test_feed_explains_each_news(client):
    news = client.get("/api/feed/fert").json()["news"]
    assert [n["id"] for n in news] == ["a", "b"]          # погода не связана, старая новость вне окна
    assert news[0]["source"] == "ТАСС"                    # название издания по-русски, в базе – из ленты
    assert [n["level"] for n in news] == ["company", "business"]
    assert news[0]["why"][0] == {"reason": "названа компания", "quote": "тестагро", "fact": "name", "place": ""}
    assert {"reason": "фосфорные удобрения", "quote": "фосфорные удобрения", "fact": "term:фосфорные удобрения",
            "place": ""} in news[1]["why"]


def test_reason_shows_the_place_in_the_article():
    body = "Премии платят не все компании.\nВ следующем году рост зарплат ждет и рабочих: технологов, наладчиков, " \
           "операторов станков с ЧПУ, сварщиков и монтажников, а также водителей грузовиков и трамваев."
    place = feed._place("станков с чпу", "Кому положена премия", body)
    assert place.startswith("…") and "операторов станков с ЧПУ, сварщиков" in place and place.endswith("…")
    assert "Премии" not in place and len(place) < 2 * feed.AROUND + 20
    assert feed._place("премии", "Премии вырастут", body) == ""          # слово видно в заголовке
    assert feed._place("станок", "Кому положена премия", body) == ""     # в статье такой формы нет


def test_feed_is_not_collected_again_at_every_poll(client, monkeypatch):
    """Полминуты лента берется из памяти, но отметки видны сразу, а после сбора новостей она собирается заново."""
    built = []
    monkeypatch.setattr(feed, "build", lambda *args, build=feed.build: built.append(args) or build(*args))
    monkeypatch.setattr(main, "KEEP", 30)
    monkeypatch.setattr(main, "KEPT", {})
    before = client.get("/api/feed/fert").json()
    client.post("/api/feedback", json={"company_id": "fert", "news_id": "b", "grade": "useless",
                                       "facts": ["term:фосфорные удобрения"]})
    after = client.get("/api/feed/fert").json()
    assert len(built) == 1 and [n["grade"] for n in after["news"]] == ["", "useless"]
    assert after["news"][1]["score"] < before["news"][1]["score"] and after["at"] == before["at"]
    assert client.get("/api/feed/fert", params={"hours": 24}).json()["at"] != before["at"]
    with connect() as conn:
        conn.execute("INSERT INTO collect_runs (started_at, finished_at, fetched, new_items, sources_ok, "
                     "sources_failed, errors) VALUES ('1', '2', 1, 1, 1, 0, '{}')")
    assert client.get("/api/feed/fert").json()["at"] != before["at"] and len(built) == 3


def test_feed_tells_why_the_score_is_lower(client):
    add_news([("e", "TASS", "В Бразилии подорожали фосфорные удобрения", 5)])
    news = client.get("/api/feed/fert").json()["news"]
    assert [n["id"] for n in news] == ["a", "b", "e"]
    assert [n["doubts"] for n in news] == [[], [], ["событие в другой стране"]]


def test_stock_market_digest_is_marked_unless_its_title_is_about_the_company():
    digest = {"id": "m", "url": "", "source": "ТАСС", "published_at": "", "title": "Индекс Мосбиржи снизился на 1%"}
    # в первой сводке компания лишь в списке подорожавших бумаг, поэтому она свернута
    why = [{"reason": "названа компания", "quote": "тестагро", "fact": "name"}]
    titles = (digest["title"], "Индекс Мосбиржи снизился, акции «Тестагро» выросли", "Цена на седан для рынка РФ")
    marked = [feed._news(digest | {"title": title}, 1, why, {"name"})["market"] for title in titles]
    assert marked == [True, False, False]
    builders = [{"fact": "term:девелопмент жилья", "quote": "застройщиков"}]
    assert not feed._market("Индекс Мосбиржи, акции «Магнита» и бумаги застройщиков: дайджест", builders)


@pytest.mark.parametrize("title, said", [
    ("Силуанов: бюджет исполнен", True), ("Кремль оценил идею лимита трафика", True),
    ("Аналитик не исключает роста", True), ("Путин провел совещание по транспорту", True),
    ("Омбудсмены встретились на границе", True), ("Путин принял участие в запуске трассы", False),
    ("СПФС: как работает система", False), ("В Госдуме предложили ограничить долю марок сетей", False),
    ("«Магнит» открыл распределительный центр", False), ("Названа цена сделки", False)])
def test_statements_are_told_from_events(title, said):
    item = {"id": "s", "url": "", "source": "ТАСС", "published_at": "", "title": title}
    assert feed._news(item, 1, [], set())["said"] is said


def test_search_puts_news_linked_with_profile_first(client):
    add_news([("e", "TASS", "Рынок ждет роста цен на бензин", 1), ("f", "TASS", "Рынок ждет роста цен на кофе", 9)])
    # слова ищутся в любой форме, связанная с профилем новость выше более свежих, остальные по совпадению и времени
    found = client.get("/api/feed/fert", params={"q": "цена"}).json()
    assert [n["id"] for n in found["news"]] == ["b", "e", "f"] and found["found"] == 3
    assert [n["level"] for n in found["news"]] == ["business", "other", "other"]
    assert found["news"][1]["why"] == [{"reason": "слова запроса", "quote": "Рынок ждет роста цен на бензин",
                                        "fact": "query"}]
    assert ids(client, q="цены на удобрения") == ["b"]     # нужны все слова запроса, предлоги не в счет
    assert ids(client, q="цена", k=1) == ["b"] and ids(client, q="на") == [] and ids(client, q="цена", hours=2) == ["e"]


def test_search_finds_every_form_of_a_word(client):
    add_news([("e", "TASS", "Производство стали выросло", 1), ("f", "TASS", "Самолёты готовы к полётам", 2),
              ("g", "TASS", "Заводы стали искать замену. Сталь подорожала", 3),
              ("h", "TASS", "Цены на рыбу стали расти", 4), ("i", "TASS", "Суда ушли в рейс", 5)])
    # «стали» в новостях чаще глагол: новость находится, только если в ней это существительное
    found = client.get("/api/feed/fert", params={"q": "сталь"}).json()["news"]
    assert {n["id"] for n in found} == {"g", "e"}
    assert {n["why"][0]["quote"] for n in found} == {"Сталь подорожала", "Производство стали выросло"}
    assert ids(client, q="производство стали") == ["e"] and ids(client, q="самолет") == ["f"]
    assert ids(client, q="судно") == ["i"]                   # форма есть и у слова «суд», ее значение не проверяется


def test_search_shows_news_with_part_of_the_words_when_none_has_all(client):
    add_news([("e", "TASS", "В Калугу привезли станки с ЧПУ", 1), ("f", "TASS", "Рынок станков вырос", 2)])
    exact = client.get("/api/feed/fert", params={"q": "станки ЧПУ"}).json()
    assert [n["id"] for n in exact["news"]] == ["e"] and exact["loose"] is False
    part = client.get("/api/feed/fert", params={"q": "токарные станки"}).json()
    assert {n["id"] for n in part["news"]} == {"e", "f"} and part["loose"] is True
    nothing = client.get("/api/feed/fert", params={"q": "космодром"}).json()
    assert nothing["news"] == [] and nothing["loose"] is False


def test_news_lists_other_outlets_and_time_it_was_saved(client):
    add_news([("a2", "Interfax", "Тестагро открыла завод", 1.5)])
    news = client.get("/api/feed/fert").json()["news"][0]
    assert news["title"] == "Тестагро открыла завод" and news["saved_at"]
    assert len(news["outlets"]) == 1 and news["outlets"][0]["url"].startswith("https://")
    assert {news["source"], news["outlets"][0]["name"]} == {"ТАСС", "Интерфакс"}


def test_feed_errors(client):
    assert client.get("/api/feed/none").status_code == 404
    assert client.get("/api/feed/fert", params={"method": "magic"}).status_code == 400
    assert client.get("/api/feed/fert", params={"method": "links"}).status_code == 503


def test_feed_at_past_date_sees_only_older_news(client):
    at = (datetime.now(timezone.utc) - timedelta(hours=3)).isoformat()
    assert ids(client, at=at) == ["b"]                    # «a» вышла позже, «d» – раньше окна в трое суток
    assert client.get("/api/feed/fert", params={"at": at}).json()["at"] == at


def test_company_profile(client):
    profile = client.get("/api/company/fert").json()
    # ключи фактов те же, что в причинах ленты: по ним страница считает новости у каждого факта
    assert profile["products"] == [{"text": "фосфорные удобрения", "key": "term:фосфорные удобрения"}]
    assert profile["geo"] == [{"text": "Москва", "key": "geo:москва"}]


def test_model_facts_have_profile_keys(client):
    profile = client.get("/api/company/fert").json()
    known = {tag["key"] for group in ("products", "inputs", "markets", "customers", "suppliers", "topics", "geo")
             for tag in profile[group]}
    assert set(feed.link_keys(COMPANY).values()) == known | {"name", "industry"}


class Answer:
    model = "fake"

    def __init__(self, text):
        self.text = text

    def chat(self, messages):
        assert "Тестагро открыла завод" in messages[1]["content"]
        return self.text


def test_impact_needs_quote_from_news(client, monkeypatch):
    good = '{"kind": "opportunity", "effect": "Больше выпуск.", "quote": "открыла завод", "action": "Оценить объем."}'
    monkeypatch.setattr(main, "make_client", lambda: Answer(good))
    assert client.get("/api/impact/fert/a").json()["kind"] == "opportunity"
    other_form = good.replace("открыла завод", "открыли заводы")
    monkeypatch.setattr(main, "make_client", lambda: Answer(other_form))
    assert client.get("/api/impact/fert/a").json()["quote"] == "открыла завод"      # показывается текст новости
    made_up = good.replace("открыла завод", "закрыла завод")
    monkeypatch.setattr(main, "make_client", lambda: Answer(made_up))
    assert "цитатой" in client.get("/api/impact/fert/a").json()["error"]
    assert client.get("/api/impact/fert/none").status_code == 404


def mark(client, news_id, grade, facts=()):
    body = {"company_id": "fert", "news_id": news_id, "grade": grade, "facts": list(facts)}
    return client.post("/api/feedback", json=body)


def test_shown_news_are_logged_and_counted_by_place(client):
    news = [{"id": "a", "action": "seen", "place": 1, "score": 5.5, "context": 2.4},
            {"id": "a", "action": "opened", "place": 1, "score": 5.5, "context": 2.4},
            {"id": "b", "action": "seen", "place": 12, "score": 1, "context": None},
            {"id": "c", "action": "seen", "place": 0, "score": 1, "context": 0.01}]       # свернутая, места у нее нет
    body = {"company_id": "fert", "method": "profile", "at": "2026-12-15T21:00:00Z", "hours": 72, "news": news}
    for _ in range(2):                                                      # повтор той же записи не считается
        assert client.post("/api/shown", json=body).status_code == 204
    mark(client, "a", "useful")

    def counts():
        with closing(feedback.connect()) as saved:
            return [row[2:-2].split(" | ")[1:] for row in shown.summary(saved)[2:]]

    assert counts() == [list(row) for row in ("11100", "00000", "10000", "00000")]
    client.delete("/api/feedback/fert")
    assert counts() == [list("00000")] * 4


def grades(client):
    return [news["grade"] for news in client.get("/api/feed/fert").json()["news"]]


def test_feedback_shows_in_feed(client):
    assert mark(client, "b", "useless", ["term:x"]).json() == {"weights": {"term:x": 0.75}}
    assert grades(client) == ["", "useless"]
    mark(client, "b", "")                                                                  # снять отметку
    assert grades(client) == ["", ""]
    assert mark(client, "b", "excellent").status_code == 422
    assert mark(client, "x", "useful").status_code == 404


def test_feedback_belongs_to_news_and_not_to_one_record(client):
    add_news([("a2", "Interfax", "Тестагро открыла завод", 1.5)])
    mark(client, "a", "useful")
    assert grades(client)[0] == "useful"
    mark(client, "a2", "medium")                                                           # та же новость
    assert grades(client)[0] == "medium"
    assert client.get("/api/health").json()["marks"] == 1


def test_feedback_changes_weights_of_facts(client):
    assert ids(client) == ["a", "b"]                                                       # названа компания, продукт
    mark(client, "a", "useless", ["name"])
    assert client.get("/api/feed/fert").json()["weights"] == {"name": 0.75}                # одна отметка – мягко
    for i in range(5):
        add_news([(f"n{i}", "TASS", f"Тестагро на выставке номер {i}", 30 + i)])
        mark(client, f"n{i}", "useless", ["name"])
    assert ids(client)[0] == "b"                                    # новости с названием компании опустились
    assert ids(client, q="завод") == ["a"]                          # на поиск отметки не влияют
    for i in range(5):
        mark(client, f"n{i}", "useful", ["name"])
    assert ids(client)[0] == "a"
    client.delete("/api/feedback/fert")
    assert client.get("/api/feed/fert").json()["weights"] == {} and set(grades(client)) == {""}


def test_digest_is_word_file(client):
    body = {"company": "Тестагро", "period": "Лента за 3 дня", "entries": [
        {"title": "Тестагро открыла завод", "url": "https://tass.example/a", "source": "ТАСС",
         "published_at": "2026-12-17T10:00:00+00:00", "reasons": ["названа компания"],
         "impact": {"kind": "opportunity", "effect": "Больше выпуск.", "action": ""}}]}
    response = client.post("/api/digest.docx", json=body)
    assert response.status_code == 200
    document = Document(BytesIO(response.content))
    assert document.paragraphs[0].text == document.core_properties.title == "Новости для компании Тестагро"
    assert document.core_properties.author == document.core_properties.comments == ""      # в шаблоне – «python-docx»
    body["entries"][0]["title"] = "Заголовок\x0b с управляющим символом"
    assert client.post("/api/digest.docx", json=body).status_code == 200
    body["entries"][0]["published_at"] = "вчера"
    assert client.post("/api/digest.docx", json=body).status_code == 422


def test_input_limits_and_unsafe_links(client):
    assert client.get("/api/feed/fert", params={"hours": 100000}).status_code == 422
    entry = {"title": "x", "url": "javascript:alert(1)", "source": "", "published_at": "2026-12-17T10:00:00+00:00"}
    bad = {"company": "Тестагро", "period": "", "entries": [entry]}
    assert client.post("/api/digest.docx", json=bad).status_code == 422
    assert feed.safe_url("javascript:alert(1)") == "" and feed.safe_url("https://tass.ru/a") == "https://tass.ru/a"


class Links:
    """Модель для M4: связывает с компанией каждую новость, где она названа. Как и кэш ответов (соединение SQLite),
    работает только в том потоке, где создана."""
    model = "fake"

    def __init__(self):
        self.thread = threading.get_ident()

    def chat(self, messages):
        if threading.get_ident() != self.thread:
            raise RuntimeError("клиент создан в другом потоке")
        found = "Тестагро" in messages[1]["content"].split("Новость:")[1]
        links = [{"fact": "n1", "quote": "Тестагро", "why": "названа"},
                 {"fact": "p1", "quote": "Тестагро", "why": "ее удобрения"}] if found else []
        return json.dumps({"links": links}, ensure_ascii=False)


def wait(client, **params):
    """Лента из фонового расчета: первый ответ – 202 с прогрессом, потом готовая лента."""
    for _ in range(100):
        response = client.get("/api/feed/fert", params=params)
        if response.status_code != 202:
            return response
        assert response.json()["pending"] and response.json()["total"] in (0, 2)     # кандидаты – a и b
        time.sleep(0.05)
    raise AssertionError("лента не построилась")


@pytest.fixture
def model(client, monkeypatch):
    """Языковая модель включена, `model(клиент)` задает, кто отвечает."""
    monkeypatch.setenv("LLM_BACKEND", "openai")
    monkeypatch.setenv("EMBED_MODEL", "")
    get_settings.cache_clear()
    return lambda make: monkeypatch.setattr(feed, "make_client", make)


def test_links_feed_is_computed_in_background(client, model):
    model(Links)
    response = wait(client, method="links")
    news = response.json()["news"]
    assert [n["id"] for n in news] == ["a"]
    name, product = news[0]["why"]
    assert name == {"reason": "названа компания", "quote": "тестагро", "why": "", "fact": "name", "place": ""}
    assert product["why"] == "ее удобрения" and product["fact"].startswith("term:")


def test_abandoned_links_feed_stops_and_starts_again(client, model, monkeypatch):
    class Closing(Links):
        def chat(self, messages):
            monkeypatch.setattr(jobs, "ABANDONED", -1)    # страницу «закрыли», пока модель читала первую новость
            return super().chat(messages)

    model(Closing)
    client.get("/api/feed/fert", params={"method": "links"})
    job = next(iter(jobs.JOBS.values()))
    job.ready.wait(5)
    assert job.cancelled and job.done == 1                # модель прочитала одну новость из двух
    skipped = jobs.poll(("закрыли до начала",), lambda job: 1)
    assert skipped.ready.wait(5) and skipped.cancelled
    monkeypatch.setattr(jobs, "ABANDONED", 90)
    model(Links)
    assert wait(client, method="links").status_code == 200


class Broken:
    model = "fake"

    def chat(self, messages):
        raise RuntimeError("сбой")


def test_links_feed_reports_error_from_thread(client, model):
    model(Broken)
    response = wait(client, method="links")
    assert response.status_code == 503 and "сбой" in response.json()["detail"]
    model(Links)                                          # ошибка показана один раз, следующий запрос считает заново
    assert wait(client, method="links").status_code == 200


class Model:
    """M5: важнее та новость, где названа компания (первый признак – name)."""

    def predict_proba(self, X):
        return np.column_stack([1 - X[:, 0], X[:, 0]])


def test_learned_feed(client, tmp_path):
    assert client.get("/api/feed/fert", params={"method": "learned"}).status_code == 503
    (tmp_path / "m5.pkl").write_bytes(pickle.dumps({"training": SimpleNamespace(model=Model())}))
    news = wait(client, method="learned", k=2).json()["news"]
    assert news[0]["id"] == "a" and news[0]["level"] == "company"


def test_unwanted_words_hide_news_except_in_search(client, monkeypatch):
    company = COMPANY.model_copy(update={"exclude": ["открыть завод"]})
    monkeypatch.setattr(store, "load_profiles", lambda folder=None: {} if folder else {"fert": company})
    assert ids(client) == ["b"] and ids(client, q="завод") == ["a"]


def test_news_saved_since_last_visit_are_counted(client):
    ago = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()
    found = client.get("/api/feed/fert/new", params={"since": ago}).json()
    assert found == {"new": 2, "title": "Тестагро открыла завод"}
    ahead = (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat()
    assert client.get("/api/feed/fert/new", params={"since": ahead}).json() == {"new": 0, "title": ""}
    assert client.get("/api/feed/no/new", params={"since": ago}).status_code == 404


def test_sources_show_fresh_news_and_last_error(client):
    conn = connect()
    with conn:
        collect.log_run(conn, "2026-12-23T10:00:00+00:00", sources_ok=23, errors={"izvestia": "HTTP 429"})
        collect.log_run(conn, "2026-12-23T10:10:00+00:00", errors={"run": "failed"})    # без сети: не о лентах
        collect.log_run(conn, collect.utc_now(), sources_ok=1, errors={"izvestia": "HTTP 429"},
                        gaps={"tass": ["2026-12-23T10:00:00+00:00", "2026-12-23T12:00:00+00:00"]})
    rows = {row["name"]: row for row in client.get("/api/sources").json()}
    assert len(rows) == len(SOURCES) and rows["ТАСС"]["day"] == 3 and rows["ТАСС"]["error"] == ""
    assert rows["ТАСС"]["gaps"] == [["2026-12-23T10:00:00+00:00", "2026-12-23T12:00:00+00:00"]]
    assert rows["Известия"] == {"name": "Известия", "last": "", "day": 0, "error": "HTTP 429", "gaps": []}


def test_health_counts_only_runs_that_reached_a_source(client):
    with connect() as conn:
        conn.executemany("INSERT INTO collect_runs (started_at, finished_at, fetched, new_items, sources_ok, "
                         "sources_failed, errors) VALUES (?, ?, 0, 0, ?, 0, '{}')",
                         [("2026-12-20T10:00", "2026-12-20T10:01", 24), ("2026-12-20T11:00", "2026-12-20T11:01", 0)])
    health = client.get("/api/health").json()
    assert health["news_last_day"] == 3 and health["marks"] == 0
    assert health["untaught"] == 0 and health["model"] is False
    assert health["last_collected"] == "2026-12-20T10:01"  # во второй раз не ответила ни одна лента


@pytest.mark.parametrize("models, available", [(["qwen2.5:14b-instruct"], True), (["gemma2:9b"], False), ([], False)])
def test_health_checks_that_server_has_the_model(client, monkeypatch, models, available):
    monkeypatch.setenv("LLM_BACKEND", "openai")
    monkeypatch.setenv("LLM_MODEL", "qwen2.5:14b-instruct")
    get_settings.cache_clear()
    answer = httpx.Response(200, json={"data": [{"id": name} for name in models]},
                            request=httpx.Request("GET", "http://localhost"))
    monkeypatch.setattr(main.httpx, "get", lambda *args, **kwargs: answer)
    assert client.get("/api/health").json()["model"] is available


def test_digest_keeps_entry_without_link(client):
    entry = {"title": "Без ссылки", "url": "", "source": "ТАСС", "published_at": "2026-12-17T10:00:00+00:00"}
    response = client.post("/api/digest.docx", json={"company": "Тестагро", "period": "", "entries": [entry]})
    assert response.status_code == 200


def test_train_on_marks_in_background(client, monkeypatch, tmp_path):
    service = tmp_path / "m5-service.pkl"
    service.write_bytes(b"old")
    assert client.post("/api/train").status_code == 400 and not service.exists()   # отметок нет: модель сервиса снята
    mark(client, "a", "useful")
    monkeypatch.setattr(training, "train", lambda embedder=None: (None, 1))
    monkeypatch.setattr(training.dense, "make_embedder", lambda: None)
    training.STATE.update(state="idle")
    assert client.post("/api/train").status_code == 202
    for _ in range(100):
        job = client.get("/api/train").json()
        if job["state"] != "running":
            break
        time.sleep(0.02)
    assert job["state"] == "done" and job["marks"] == 1 and job["used"] == 1


def test_health_counts_marks_the_model_has_not_seen(client, tmp_path):
    mark(client, "a", "useful")
    assert client.get("/api/health").json()["untaught"] == 1
    model, later = tmp_path / "m5-service.pkl", time.time() + 60
    model.write_bytes(b"model")
    os.utime(model, (later, later))                   # обучение прошло после отметки
    health = client.get("/api/health").json()
    assert health["marks"] == 1 and health["untaught"] == 0


def test_reason_text_on_page():
    place = lambda key: feed._reason(Evidence("geo", key, ["x"], False))  # noqa: E731
    assert place("region:Мурманская область") == "география: Мурманская область"
    assert place("country:ЮЖНАЯ КОРЕЯ") == "география: Южная Корея" and place("country:США") == "география: США"
    assert feed.plain("Ключевая ставка и стоимость заёмных денег") == "Ключевая ставка и стоимость заемных денег"


def test_jobs_wait_for_each_other(monkeypatch):
    monkeypatch.setattr(jobs, "WAIT", 0)
    jobs.JOBS.clear()
    release, order = threading.Event(), []

    def slow(job):
        release.wait(5)
        order.append("slow")
        return "slow"

    first = jobs.poll(("slow",), slow)
    second = jobs.poll(("fast",), lambda job: order.append("fast") or "fast")
    assert jobs.ahead(first) == 0 and jobs.ahead(second) == 1 and second.finished is None
    release.set()
    assert second.ready.wait(5) and order == ["slow", "fast"] and jobs.ahead(second) == 0


def test_extreme_dates_and_characters_are_not_server_errors(client):
    for at in ("0001-01-01T00:00", "9999-12-31T23:59"):
        assert client.get("/api/feed/fert", params={"at": at}).status_code == 422
    entry = {"title": "Завод\ufffe", "url": "", "source": "Т", "published_at": "2026-12-16T09:00:00Z"}
    digest = {"company": "Т", "period": "Сутки", "entries": [entry]}
    assert client.post("/api/digest.docx", json=digest).status_code == 200
    digest["entries"] = [{**entry, "published_at": "0001-01-01T00:00:00Z"}]
    assert client.post("/api/digest.docx", json=digest).status_code == 422


def test_country_names_keep_small_words():
    names = ["БОСНИЯ И ГЕРЦЕГОВИНА", "КОТ Д'ИВУАР", "ЮЖНАЯ КОРЕЯ", "США"]
    assert [feed.country(name) for name in names] == ["Босния и Герцеговина", "Кот д'Ивуар", "Южная Корея", "США"]
