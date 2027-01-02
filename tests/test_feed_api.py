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
from backend.company import registry, store, wiki
from backend.company.schema import CompanyProfile
from backend.config import get_settings
from backend.eval import m5, report
from backend.llm.client import CachedClient
from backend.match import ask, context, impact, learned
from backend.match.score import Evidence, Match
from backend.news import collect, silence
from backend.news.sources import SOURCES
from backend.news.store import connect, regroup, save_items
from backend.service import ahead, check, feed, feedback, jobs, meaning, reasons, shown, training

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
    monkeypatch.setattr(registry, "activities", lambda inn: [])
    jobs.JOBS.clear()
    add_news([("a", "TASS", "Тестагро открыла завод", 2), ("b", "TASS", "Цены на фосфорные удобрения выросли", 5),
              ("c", "TASS", "Прогноз погоды", 1), ("d", "TASS", "Тестагро отчиталась", 24 * 10)])
    yield TestClient(main.app)
    get_settings.cache_clear()


def ids(client, **params):
    return [news["id"] for news in client.get("/api/feed/fert", params=params).json()["news"]]


def test_companies_and_pages(client):
    assert client.get("/api/companies").json() == [{"id": "fert", "name": "Тестагро", "inn": None, "aliases": [],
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


def test_main_reason_goes_first():
    """По первой причине судят о новости в ленте и в уведомлении, а у ставки RUONIA первой стояла Москва."""
    item = {"id": "r", "url": "", "source": "Банк России", "published_at": "", "title": "Ставка RUONIA снизилась"}
    found = [Evidence("geo", "region:Москва", ["Москве"], False), Evidence("term", "вклады", ["вкладам"], False),
             Evidence("topic", "key_rate", ["ставка"], True)]
    why = feed._matched(item, Match("r", 1, found))["why"]
    assert [reason["quote"] for reason in why] == ["ставка", "вкладам", "Москве"]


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


def test_search_says_where_the_news_stands_in_the_feed(client):
    def where(query, **params):
        return [n.get("where") for n in client.get("/api/feed/fert", params={"q": query, **params}).json()["news"]]
    assert where("цены") == ["В ленте на 2-м месте"] and where("завод") == ["В ленте на 1-м месте"]
    assert where("погода") == ["В ленте нет: слов профиля в новости нет"]
    assert where("погода", method="learned") == [None]        # порядок M5 считается отдельно, его здесь нет


def test_search_finds_every_form_of_a_word(client):
    add_news([("e", "TASS", "Производство стали выросло", 1), ("f", "TASS", "Самолёты готовы к полётам", 2),
              ("g", "TASS", "Заводы стали искать замену. Сталь подорожала", 3),
              ("h", "TASS", "Цены на рыбу стали расти", 4), ("i", "TASS", "Суда ушли в рейс", 5)])
    # «стали» в новостях чаще глагол: новость находится, только если в ней это существительное
    found = client.get("/api/feed/fert", params={"q": "сталь"}).json()["news"]
    assert {n["id"] for n in found} == {"g", "e"}
    assert {n["why"][0]["quote"] for n in found} == {"Сталь подорожала", "Производство стали выросло"}
    assert ids(client, q="производство стали") == ["e"] and ids(client, q="самолет") == ["f"]
    title = "Порт принял судно с зерном " + "и удобрениями для хозяйств " * 20
    add_news([("j", "TASS", title, 6)])
    long = client.get("/api/feed/fert", params={"q": "порт"}).json()["news"][0]["why"][0]["quote"]
    assert len(long) <= 201 and title.startswith(long[:-1] + " ")   # длинная фраза обрывается на целом слове
    assert ids(client, q="судно", hours=6) == ["i"]          # форма есть и у слова «суд», ее значение не проверяется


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


def test_translated_news_keeps_its_original_title(client):
    add_news([("e", "CNBC", "Fertilizer prices rise", 3)])
    with closing(connect()) as conn, conn:
        conn.execute("INSERT INTO translations VALUES ('e', 'qwen', 'Фосфорные удобрения дорожают', '', '2026-12-29')")
    found = {news["id"]: (news["title"], news["original"]) for news in client.get("/api/feed/fert").json()["news"]}
    assert found["e"] == ("Фосфорные удобрения дорожают", "Fertilizer prices rise") and found["b"][1] == ""


def test_feed_errors(client):
    assert client.get("/api/feed/none").status_code == 404
    assert client.get("/api/feed/fert", params={"method": "magic"}).status_code == 400
    assert client.get("/api/feed/fert", params={"method": "impact"}).status_code == 503       # модель выключена


def test_feed_at_past_date_sees_only_older_news(client):
    at = (datetime.now(timezone.utc) - timedelta(hours=3)).isoformat()
    assert ids(client, at=at) == ["b"]                    # «a» вышла позже, «d» – раньше окна в трое суток
    assert client.get("/api/feed/fert", params={"at": at}).json()["at"] == at


def test_company_profile(client):
    profile = client.get("/api/company/fert").json()
    # ключи фактов те же, что в причинах ленты: по ним страница считает новости у каждого факта
    assert profile["products"] == [{"text": "фосфорные удобрения", "key": "term:фосфорные удобрения"}]
    assert profile["geo"] == [{"text": "Москва", "key": "geo:москва"}]


class Answer:
    model = "fake"

    def __init__(self, text):
        self.text = text

    def chat(self, messages):
        assert "Тестагро открыла завод" in messages[1]["content"]
        return self.text


def test_impact_of_one_news(client, monkeypatch):
    answer = {"sense": "Ещё один завод", "strength": 2, "term": "месяцы", "type": "производство",
              "check": "Проверить, вырос ли объем",
              "gain": {"fact": "p1", "how": "Вырастет выпуск", "if": "завод загрузят", "quote": "открыла завод"}}
    monkeypatch.setattr(main, "make_client", lambda: Answer(json.dumps(answer, ensure_ascii=False)))
    found = client.get("/api/impact/fert/a").json()
    assert found["kind"] == "opportunity" and found["sense"] == "Еще один завод" and found["loss"] is None
    assert found["gain"]["fact"] == "продукт: фосфорные удобрения" and found["check"] == "вырос ли объем"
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
         "impact": {"kind": "Возможность",
                    "lines": [["Возможность.", "Вырастет выпуск."], ["Что сделать.", "Закупить газ"]]}}]}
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


class Reading:
    """Модель сервиса: о компании те новости, где она названа, и каждая из них обещает выигрыш. Как и кэш ответов
    (соединение SQLite), работает только в том потоке, где создана."""
    model = "fake"

    def __init__(self):
        self.thread = threading.get_ident()

    def found(self, messages):
        if threading.get_ident() != self.thread:
            raise RuntimeError("клиент создан в другом потоке")
        return "Тестагро" in messages[1]["content"].split("\n\nНовость")[1]

    def choose(self, messages, options):
        return json.dumps({"2": 1.0} if self.found(messages) else {"0": 1.0})

    def chat(self, messages):
        assert self.found(messages)                       # постороннюю новость модель не разбирает
        gain = {"fact": "p1", "how": "Вырастет выпуск удобрений", "quote": "Тестагро"}
        return json.dumps({"sense": "Новый завод", "gain": gain, "strength": 2, "type": "производство"},
                          ensure_ascii=False)


def wait(client, **params):
    """Лента, когда закончены все фоновые расчеты: обучение, проверка новостей и разбор влияния."""
    for _ in range(100):
        response = client.get("/api/feed/fert", params=params)
        body = response.json()
        running = [part for part in ("checked", "studied") if (body.get(part) or {}).get("running")]
        if response.status_code != 202 and not running:
            return response
        time.sleep(0.05)
    raise AssertionError("лента не построилась")


@pytest.fixture
def model(client, monkeypatch, tmp_path):
    """Языковая модель включена, `model(клиент)` задает, кто отвечает."""
    monkeypatch.setenv("LLM_BACKEND", "openai")
    monkeypatch.setenv("EMBED_MODEL", "")
    get_settings.cache_clear()

    def answers(make):
        monkeypatch.setattr(check, "make_client", lambda **settings: CachedClient(make(), tmp_path / "answers.db"))
    return answers


def test_impact_feed_studies_news_that_passed_the_check(client, model):
    model(Reading)
    body = wait(client, method="impact").json()
    assert body["checked"] == {"done": 2, "total": 2, "running": False}
    assert body["studied"] == {"done": 1, "total": 1, "waiting": [], "left": 0, "running": False}
    about, alien = body["news"]
    assert about["id"] == "a" and about["impact"]["kind"] == "opportunity" and about["impact"]["strength"] == 2
    assert alien["unrelated"] and "impact" not in alien
    # в ленте «По профилю» тех же разборов нет
    assert "studied" not in (plain := wait(client).json()) and "impact" not in plain["news"][0]


def test_only_first_news_are_studied_until_the_user_asks(client, model, monkeypatch):
    """Разбор двадцати новостей занимал 11 минут, даже если пользователь прочтет три."""
    add_news([("e", "TASS", "Тестагро строит порт", 2), ("f", "TASS", "Тестагро купила вагоны", 3)])
    monkeypatch.setattr(impact, "AHEAD", 1)
    model(Reading)
    body = wait(client, method="impact").json()
    assert (body["studied"]["done"], body["studied"]["left"]) == (1, 2)
    assert sum("impact" in n for n in body["news"]) == 1
    body = wait(client, method="impact", deep=True).json()
    assert (body["studied"]["done"], body["studied"]["left"]) == (3, 0)
    # готовые разборы остаются на странице и без просьбы
    assert sum("impact" in n for n in wait(client, method="impact").json()["news"]) == 3


def test_places_are_settled_when_the_rest_cannot_rise_above():
    def entry(score, context=2.0, market=False):
        return {"score": score, "context": context, "market": market}
    news = [entry(9.0), entry(6.0), entry(5.9), entry(7.0, context=None), entry(8.0, market=True)]
    feed.settle(news, 3.0, cap=2)                         # непроверенная с баллом 3 поднимется самое большее до 6
    assert [n["settled"] for n in news] == [True, True, False, False, False]
    feed.settle(news, 7.0, cap=1)                         # M5: на месте те, кто выше первой непроверенной
    assert [n["settled"] for n in news] == [True, False, False, False, False]
    feed.settle(news, 0, cap=2)                           # проверены все
    assert all(n["settled"] for n in news)


def test_study_starts_with_ten_news_or_with_five_after_forty_answers():
    ids = [f"n{place}" for place in range(12)]
    assert impact.ready_part(ids, 15) == ids[:10] and impact.ready_part(ids[:9], 39) == []
    assert impact.ready_part(ids[:9], 40) == ids[:5] and impact.ready_part(ids[:4], 90) == []


def test_first_news_are_studied_before_the_rest_are_checked(client, model, monkeypatch):
    calls, gate = [], threading.Event()

    class Slow(Reading):
        def choose(self, messages, options):
            calls.append("проверка")
            if len(calls) > 1:
                assert gate.wait(5)                       # вторая новость проверяется, пока страница не спросит снова
            return super().choose(messages, options)

        def chat(self, messages):
            calls.append("разбор")
            return super().chat(messages)

    add_news([("e", "TASS", "Цены на фосфорные удобрения упали", 30),
              ("f", "TASS", "Рынок ждет фосфорные удобрения", 40)])
    monkeypatch.setattr(impact, "SOON", 1)
    model(Slow)
    first = client.get("/api/feed/fert", params={"method": "impact"}).json()
    assert first["studied"] == {"done": 0, "total": 5, "waiting": [], "left": 0, "running": False}
    assert first["checked"]["running"]
    while not calls:
        time.sleep(0.01)
    while not (body := client.get("/api/feed/fert", params={"method": "impact"}).json())["studied"]["running"]:
        time.sleep(0.01)
    assert body["studied"]["waiting"] == ["a"] and body["checked"] == {"done": 1, "total": 4, "running": True}
    assert [n["id"] for n in body["news"] if n["settled"]] == ["a"]
    gate.set()
    wait(client, method="impact")
    assert calls == ["проверка", "проверка", "разбор", "проверка", "проверка"]


def test_abandoned_reading_stops_and_starts_again(client, model, monkeypatch):
    class Closing(Reading):
        def choose(self, messages, options):
            monkeypatch.setattr(jobs, "ABANDONED", -1)    # страницу «закрыли», пока модель читала первую новость
            return super().choose(messages, options)

    model(Closing)
    client.get("/api/feed/fert")
    job = next(iter(jobs.JOBS.values()))
    job.ready.wait(5)
    assert job.cancelled and job.done == 1                # модель прочитала одну новость из двух
    skipped = jobs.poll(("закрыли до начала",), lambda job: 1)
    assert skipped.ready.wait(5) and skipped.cancelled
    monkeypatch.setattr(jobs, "ABANDONED", 90)
    model(Reading)
    assert wait(client).json()["checked"]["done"] == 2


def test_news_are_read_ahead_for_opened_feeds(client, model):
    model(Reading)
    assert ahead.recent() == []
    wait(client, method="impact", hours=24)
    [(company, hours)] = ahead.recent()
    assert (company.id, hours) == ("fert", 24)
    wait(client, at="2026-12-10T00:00")                   # лента на прошлую дату новых новостей не ждет
    assert len(ahead.recent()) == 1
    assert ahead.check_feed(company, 24, Reading()) == 0 and ahead.study_feed(company, 24, Reading()) == 0
    add_news([("e", "TASS", "Тестагро строит порт", 1)])
    assert ahead.check_feed(company, 24, Reading()) == 1


def test_first_visible_news_are_studied():
    """Свернутые новости модель не разбирает: похожие, посторонние, сводки и третью новость одной общей темы."""
    def entry(news_id, topic="", **other):
        why = [{"fact": f"topic:{topic}"}] if topic else [{"fact": "term:сталь"}]
        return {"id": news_id, "why": why, "level": "industry" if topic else "business", "market": False,
                "unrelated": False, "context": 2.0, "under": "", **other}
    news = [entry("r1", "key_rate"), entry("r2", "key_rate"), entry("steel"), entry("same", under="steel"),
            entry("r3", "key_rate"), entry("alien", unrelated=True), entry("unread", context=None),
            entry("index", market=True), entry("last")]
    topics = feed.common_topics(news)
    assert topics == dict.fromkeys(("r1", "r2", "r3"), "topic:key_rate")
    news = [{**one, "topic": topics.get(one["id"], "")} for one in news]
    assert feed.visible(news, 20) == ["r1", "r2", "steel", "last"] and feed.visible(news, 2) == ["r1", "r2"]


class Embedder:
    """Близость по смыслу: новости о погоде и удобрениях «похожи», остальные нет."""

    def __init__(self):
        self.memory, self.asked = {}, []

    def known(self, texts):
        return [self.memory.get(text) for text in texts]

    def embed(self, texts):
        self.asked += texts
        for text in texts:
            near = "погод" in text.lower() or "удобрени" in text.lower()
            self.memory[text] = np.array([1.0, 0.1] if near else [0.0, 1.0], dtype=np.float32)
        return self.known(texts)


class Agrees(Reading):
    def choose(self, messages, options):
        return json.dumps({"2": 1.0})


@pytest.mark.parametrize("reader, shown", [(Agrees, True), (Reading, False)])
def test_news_close_in_meaning_are_shown_if_the_model_agrees(client, model, monkeypatch, reader, shown):
    embedder = Embedder()
    monkeypatch.setattr(meaning, "_embedder", lambda: embedder)
    model(reader)
    assert "c" not in [n["id"] for n in wait(client).json()["news"]]        # векторов новостей еще нет
    assert ahead.index() == 3 and ahead.index() == 0      # считаются один раз
    weather = [n for n in wait(client).json()["news"] if n["id"] == "c"]
    assert bool(weather) == shown
    if shown:
        assert weather[0]["why"] == [{"reason": "фосфорные удобрения", "quote": "", "place": "",
                                      "fact": "term:фосфорные удобрения"}]
        assert weather[0]["level"] == "business" and not weather[0]["market"]


@pytest.mark.parametrize("reader, shown", [(Agrees, ["a", "b", "c"]), (Reading, ["a"])])
def test_news_found_by_words_and_by_meaning_is_shown_once(client, model, monkeypatch, reader, shown):
    """Новость об удобрениях близка и по смыслу, а по словам в проверяемые не вошла. Она не повторяется, не
    сворачивается под саму себя и без связи с компанией не показывается."""
    embedder = Embedder()
    monkeypatch.setattr(meaning, "_embedder", lambda: embedder)
    monkeypatch.setattr(feed, "DEPTH", 1)
    monkeypatch.setattr(context, "DEPTH", 1)
    ahead.index()
    model(reader)
    news = {n["id"]: n for n in wait(client).json()["news"]}
    assert sorted(news) == shown and len(wait(client).json()["news"]) == len(shown)
    assert not any(n["under"] or n["unrelated"] for n in news.values())
    if "b" in shown:
        reasons = [(why["quote"], why["fact"]) for why in news["b"]["why"]]
        assert ("фосфорные удобрения", "term:фосфорные удобрения") in reasons and ("", reasons[0][1]) not in reasons


def test_marks_change_news_found_by_meaning():
    def entry(news_id, score, market=False):
        return {"id": news_id, "score": score, "market": market, "why": [{"fact": "term:удобрения"}]}
    found = {"news": [entry("a", 3.0)], "near": [entry("b", 1.0), entry("index", 1.0, market=True)]}
    news, near, first = feed.candidates(found, {"term:удобрения": 0.5}, 5)
    assert [(n["id"], n["score"]) for n in news + near] == [("a", 1.5), ("b", 0.5)] and first == ["a", "b"]


def test_vectors_are_prepared_for_the_longest_opened_feed(client, monkeypatch):
    embedder = Embedder()
    monkeypatch.setattr(meaning, "_embedder", lambda: embedder)
    add_news([("old", "TASS", "Старая новость", 300)])
    assert ahead.index() == 3                             # обычный период – неделя
    ahead.opened("fert", 720)
    assert ahead.index() == 2


def test_other_feeds_are_checked_after_opened_ones(client, monkeypatch):
    other, done = COMPANY.model_copy(update={"id": "other"}), []
    monkeypatch.setattr(store, "load_profiles", lambda folder=None: {} if folder else {"fert": COMPANY, "other": other})
    monkeypatch.setattr(ahead, "index", lambda: done.append("векторы"))
    monkeypatch.setattr(ahead, "check_feed", lambda company, hours, _: done.append(("проверка", company.id, hours)))
    monkeypatch.setattr(ahead, "study_feed", lambda company, hours, _: done.append(("разбор", company.id, hours)))
    ahead.opened("other", 24)
    assert ahead.read_all(None, ahead.last_collected())
    assert done == ["векторы", ("проверка", "other", 24), ("разбор", "other", 24), ("проверка", "fert", 168)]
    done.clear()
    assert not ahead.read_all(None, "прежний сбор") and ("проверка", "fert", 168) not in done


def test_unrelated_news_are_folded_after_the_model_reads_them(client, model):
    model(Reading)
    first = client.get("/api/feed/fert").json()           # лента открывается сразу, модель читает в фоне
    assert first["checked"] == {"done": 0, "total": 2, "running": True}
    assert not any(n["unrelated"] for n in first["news"])
    for _ in range(100):
        shown = client.get("/api/feed/fert").json()
        if shown["checked"]["done"] == 2:
            break
        time.sleep(0.02)
    assert shown["checked"] == {"done": 2, "total": 2, "running": False}
    assert {n["id"]: (n["context"], n["unrelated"]) for n in shown["news"]} == {"a": (2.0, False), "b": (0.0, True)}
    assert shown["news"][0]["score"] == pytest.approx(2 * first["news"][0]["score"], abs=0.02)
    since = {"since": "2026-01-01T00:00:00+00:00"}
    new = client.get("/api/feed/fert/new", params=since).json()
    assert new["new"] == 1 and [event["title"] for event in new["events"]] == ["Тестагро открыла завод"]
    assert client.get("/api/feed/fert/new", params={"since": new["last"]}).json()["events"] == []
    add_news([("n", "TASS", "Тестагро строит порт", 1)])  # модель ее еще не читала: о соседних сообщать рано
    assert client.get("/api/feed/fert/new", params=since).json()["events"] == []
    wait(client)
    assert len(client.get("/api/feed/fert/new", params=since).json()["events"]) == 2
    with connect() as conn:
        conn.execute("DELETE FROM news_items WHERE id = 'n'")
    mark(client, "b", "medium")                           # отметка пользователя важнее ответа модели
    assert not any(n["unrelated"] for n in client.get("/api/feed/fert").json()["news"])
    assert client.get("/api/feed/fert", params={"q": "урожай"}).json()["checked"] is None


def test_order_depends_on_context():
    news = [{"id": "a", "score": 3.0}, {"id": "b", "score": 2.0}, {"id": "c", "score": 1.0}]
    ordered = feed.by_context(news, {"a": 0.1, "c": 2.5})
    assert [(n["id"], n["score"]) for n in ordered] == [("c", 2.5), ("b", 2.0), ("a", 0.3)]  # b еще не проверена


def test_only_first_news_are_checked(client, model, monkeypatch):
    model(Reading)
    monkeypatch.setattr(context, "DEPTH", 1)
    body = client.get("/api/feed/fert").json()
    assert body["checked"]["total"] == 1 and [n["id"] for n in body["news"]] == ["a"] and body["found"] == 2


def test_check_stops_when_the_model_fails(client, model):
    model(Broken)
    assert client.get("/api/feed/fert").json()["checked"]["running"]
    time.sleep(0.1)
    assert client.get("/api/feed/fert").json()["checked"] == {"done": 0, "total": 2, "running": False}


def test_check_gives_way_to_the_user(client, model):
    release = threading.Event()

    class Slow(Reading):
        def choose(self, messages, options):
            release.wait(5)
            return super().choose(messages, options)

    model(Slow)
    client.get("/api/feed/fert")
    check_job = next(iter(jobs.JOBS.values()))
    asked = jobs.poll(("пользователь",), lambda job: "готово", wait=0)
    release.set()
    assert asked.ready.wait(5) and asked.result == "готово"
    assert check_job.cancelled and check_job.done == 1    # прочитана одна новость, остальные дочитает следующий запрос


def test_unfinished_answer_is_dropped_only_when_its_page_is_closed(client, monkeypatch):
    monkeypatch.setattr(check, "make_client", lambda tick, heard=None: tick)
    job, release = jobs.Job(lambda job: None), threading.Event()
    tick = check.client_for(job)
    try:
        jobs.poll(("идет",), lambda job: release.wait(5), wait=0.1)
        job.polled = time.monotonic() - check.LEFT - 1
        tick()                                            # страницу закрыли, но модель больше никому не нужна
        jobs.poll(("ждет",), lambda job: None, wait=0)
        with pytest.raises(jobs.Cancelled):
            tick()
        job.polled = time.monotonic()
        tick()                                            # страница открыта: ответ дописывается
    finally:
        release.set()


def test_reading_ahead_starts_the_broken_answer_again(client):      # у `client` своя база и своя очередь к модели
    asked, news = [], [{"id": "a"}, {"id": "b"}]

    def ask(client, company, item):
        asked.append(item["id"])
        if len(asked) == 2:                               # пользователь открыл ленту, пока писался второй ответ
            raise jobs.Cancelled
    ahead.read(None, COMPANY, news, ask)
    assert asked == ["a", "b", "a", "b"]                  # первый ответ во второй раз берется из кэша


def test_reading_ahead_waits_for_the_user(client, model):
    model(Reading)
    release, asked = threading.Event(), []

    class Watched(Reading):
        def choose(self, messages, options):
            asked.append(jobs.busy())
            return super().choose(messages, options)

    job = jobs.poll(("пользователь",), lambda job: release.wait(5))
    thread = threading.Thread(target=lambda: ahead.check_feed(COMPANY, 24, Watched()))
    thread.start()
    time.sleep(0.2)
    assert asked == [] and job.finished is None
    release.set()
    thread.join(5)
    assert asked and not any(asked)


class Broken:
    model = "fake"

    def chat(self, messages, options=""):
        raise RuntimeError("сбой")

    choose = chat


class Model:
    """M5: важнее та новость, где названа компания (первый признак – name)."""

    def predict_proba(self, X):
        return np.column_stack([1 - X[:, 0], X[:, 0]])


class Spoiled:
    def predict_proba(self, X):
        raise RuntimeError("сбой")


def save_m5(folder, model):
    (folder / "m5.pkl").write_bytes(pickle.dumps({"training": SimpleNamespace(model=model)}))


def test_error_from_thread_is_shown_once(client, tmp_path):
    save_m5(tmp_path, Spoiled())
    response = wait(client, method="learned")
    assert response.status_code == 503 and "сбой" in response.json()["detail"]
    save_m5(tmp_path, Model())                            # следующий запрос считает заново
    assert wait(client, method="learned").status_code == 200


def test_learned_feed(client, tmp_path):
    assert client.get("/api/feed/fert", params={"method": "learned"}).status_code == 503       # нет и строк dev
    save_m5(tmp_path, Model())
    news = wait(client, method="learned", k=2).json()["news"]
    assert news[0]["id"] == "a" and news[0]["level"] == "company"


def test_learned_feed_works_right_after_installation(client, tmp_path, monkeypatch):
    """Файла модели в репозитории нет, она обучается на сохраненных строках dev один раз."""
    calls = []
    monkeypatch.setattr(m5, "saved_data", lambda: ("X", "y", "groups"))
    monkeypatch.setattr(learned, "train", lambda *data: calls.append(data) or SimpleNamespace(model=Model()))
    assert wait(client, method="learned").json()["news"][0]["id"] == "a"
    assert wait(client, method="learned", k=1).status_code == 200 and calls == [("X", "y", "groups")]
    assert (tmp_path / "m5-start.pkl").exists() and not (tmp_path / "m5.pkl").exists()


def test_unwanted_words_hide_news_except_in_search(client, monkeypatch):
    company = COMPANY.model_copy(update={"exclude": ["открыть завод"]})
    monkeypatch.setattr(store, "load_profiles", lambda folder=None: {} if folder else {"fert": company})
    assert ids(client) == ["b"] and ids(client, q="завод") == ["a"]


def test_news_saved_since_last_visit_are_counted(client):
    ago = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()
    found = client.get("/api/feed/fert/new", params={"since": ago}).json()
    assert found == {"new": 2, "title": "Тестагро открыла завод", "name": "Тестагро", "last": "", "events": []}
    ahead = (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat()
    assert client.get("/api/feed/fert/new", params={"since": ahead}).json()["new"] == 0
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
    assert rows["Известия"] == {"name": "Известия", "last": "", "day": 0, "error": "HTTP 429", "gaps": [],
                                "silent": None, "strange": []}


def test_last_news_is_never_from_the_future(client):
    conn, now = connect(), datetime.now(timezone.utc)
    with conn:
        conn.execute("UPDATE news_items SET published_at = ?, fetched_at = ? WHERE source_id = 'tass'",
                     ((now + timedelta(hours=5)).isoformat(), now.isoformat()))
    assert {row["name"]: row["last"] for row in client.get("/api/sources").json()}["ТАСС"] == now.isoformat()


def test_silent_source_is_named(client, monkeypatch):
    """ComNews с четверга отвечал пустой лентой, и справка писала, что так и должно быть."""
    monkeypatch.setattr(silence, "silent", lambda conn, now: {"comnews": {"hours": 45, "usual": 10.0}})
    assert client.get("/api/health").json()["silent"] == ["ComNews"]
    rows = {row["name"]: row["silent"] for row in client.get("/api/sources").json()}
    assert rows["ComNews"] == {"hours": 45, "usual": 10.0} and rows["ТАСС"] is None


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


def test_similar_news_go_under_the_first(client):
    add_news([("x", "TASS", "ЕС принял 22-й пакет санкций против Тестагро", 3),
              ("y", "RBC", "22-й пакет санкций: ЕС продлевает запреты для Тестагро и лишает ее кредитов", 4),
              ("z", "RBC", "Тестагро и санкции: прогноз аналитика", 5)])
    under = {n["id"]: n["under"] for n in client.get("/api/feed/fert").json()["news"]}
    assert under == {"a": "", "b": "", "x": "", "y": "x", "z": ""}


def test_market_reports_do_not_hide_other_news():
    report = {"id": "m", "title": "Индекс Мосбиржи вырос после решения по ставке", "market": True}
    other = {"id": "n", "title": "Мосбиржи индекс вырос: решение по ставке", "market": False}
    assert feed.similar([report, other]) == {}
    assert feed.similar([{**report, "market": False}, other]) == {"n": "m"}


def test_one_event_in_other_words_goes_under_the_first():
    egg = {"id": "a", "title": "ФАС предупредила производителей яиц о необходимости снизить цены", "market": False,
           "published_at": "2026-12-16T16:05:00+00:00"}
    same = {**egg, "id": "b", "title": "ФАС призвала участников рынка яиц к ответственному ценообразованию",
            "published_at": "2026-12-17T07:03:00+00:00"}
    vectors = {"a": np.array([1.0, 0.0]), "b": np.array([0.9, 0.436])}
    assert feed.similar([egg, same]) == {}                # по одним заголовкам не видно
    assert feed.similar([egg, same], vectors) == {"b": "a"}
    assert feed.similar([egg, same], {**vectors, "b": np.array([0.8, 0.6])}) == {}
    assert feed.similar([egg, {**same, "published_at": "2026-12-18T07:03:00+00:00"}], vectors) == {}
    third = {**same, "id": "c", "title": "Рынок яиц: ФАС ждет снижения цен вслед за зерном"}      # близка только к b
    assert feed.similar([egg, same, third], {**vectors, "c": np.array([0.6, 0.8])}) == {"b": "a", "c": "a"}


def test_failed_job_does_not_remove_the_one_started_after_it():
    """Две вкладки ждали один расчет, он не удался. Первая начала его заново, и вторая этот новый расчет не убирает."""
    again = jobs.Job(lambda job: "готово")

    def work(job):
        jobs.JOBS["вкладки"] = again
        raise ValueError("сбой")
    assert jobs.poll("вкладки", work).error == "сбой"
    assert jobs.JOBS.pop("вкладки") is again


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


def test_question_is_answered_from_found_news(client, model, monkeypatch):
    class Answering(Reading):
        def chat(self, messages):
            text = messages[1]["content"]
            assert text.endswith("Вопрос: Что с ценами на удобрения?") and "Цены на фосфорные удобрения выросли" in text
            number = 1 + text.split("Новости:\n")[1].split("\n\n").index(
                next(part for part in text.split("Новости:\n")[1].split("\n\n") if "Цены на фосфорные" in part))
            points = [{"text": "Цены выросли", "news": number, "quote": "цены на фосфорные удобрения"},
                      {"text": "Цены выросли на 15%", "news": number, "quote": "цены на фосфорные удобрения"},
                      {"text": "Экспорт запрещен", "news": number, "quote": "экспорт запрещен"},
                      {"text": "Склады пусты", "news": 40, "quote": "склады"}]
            return json.dumps({"points": points, "missing": "Насколько выросли"}, ensure_ascii=False)

    model(Answering)
    for _ in range(100):
        body = client.get("/api/feed/fert", params={"q": "Что с ценами на удобрения?"}).json()
        if not body["answer"]["running"]:
            break
        time.sleep(0.02)
    # число не из новости, чужая цитата и несуществующая новость не показываются
    assert [(p["text"], p["news"]) for p in body["answer"]["points"]] == [("Цены выросли", "b")]
    assert body["answer"]["dropped"] == 3 and body["answer"]["missing"] == "насколько выросли"
    assert body["news"][0]["id"] == "b" and body["news"][0]["why"][0]["fact"] == "query"
    assert "answer" not in client.get("/api/feed/fert", params={"q": "удобрения"}).json()


@pytest.mark.parametrize("text, shown", [("18 декабря 2026 года ставка снижена до 14%", 1),
                                         ("Ставка снижена 17 декабря", 0), ("Ставка снижена на 18%", 0)])
def test_answer_may_name_only_the_day_of_the_news(text, shown):
    item = {"id": "a", "title": "Ключевая ставка снижена до 14%", "summary": "", "body": "",
            "published_at": "2026-12-18T10:30:00+00:00"}
    reply = json.dumps({"points": [{"text": text, "news": 1, "quote": "ставка снижена"}]}, ensure_ascii=False)
    assert len(ask.checked(reply, "Когда снизили ставку?", [item])["points"]) == shown


PRICES = [("review", "2026-12-25T06:28", "Июль 2026. На 1 июля 2026 года доллар стоил ₽78, Brent – $71,5 за баррель."),
          ("old", "2026-12-24T11:34", "Brent торгуется у $90,5 за баррель."),
          ("fresh", "2026-12-25T05:23", "Цены на нефть слабо изменились, Brent закрылась на отметке $90,8 за баррель.")]


def answers(question, *points):
    """Что покажет сервис: `points` – утверждение модели, номер новости и цитата."""
    items = [{"id": name, "title": text, "summary": "", "body": "", "published_at": f"{at}:00+00:00"}
             for name, at, text in PRICES]
    reply = {"points": [{"text": text, "news": number, "quote": quote} for text, number, quote in points]}
    found = ask.checked(json.dumps(reply, ensure_ascii=False), question, items)
    return [(point["text"], point["news"]) for point in found["points"]], found["dropped"]


def test_current_price_comes_first_and_past_one_is_dated():
    """На вопрос о цене нефти сервис первым называл июльское значение из обзора и дату не писал."""
    said = [("Brent стоит $71,5", 1, "Brent – $71,5"), ("Brent стоит $90,5", 2, "у $90,5 за баррель"),
            ("Brent стоит $90,8", 3, "на отметке $90,8")]
    past = ("Brent стоит $71,5 (на 1 июля 2026 года)", "review")
    assert answers("Сколько стоит баррель Brent?", *said) == (
        [("Brent стоит $90,8", "fresh"), ("Brent стоит $90,5", "old"), past], 0)
    # в вопросе с датой порядок не меняется, прогноз выше текущей цены сам не поднимается
    assert answers("Сколько стоила нефть 24 декабря?", *said)[0][0] == past
    later = ("Цены на нефть слабо изменились", 3, "Цены на нефть слабо изменились")
    assert answers("Почем нефть?", said[1], later)[0] == [("Brent стоит $90,5", "old"), (later[0], "fresh")]


@pytest.mark.parametrize("quote, shown", [
    ("частота покупок", "Оборот сетей в 2026 г. вырос на 12%, потому что выросла частота покупок"),
    ("вырос на 12%, потому что выросла", "вырос на 12%, потому что выросла"),
    ("средний чек", "средний чек")])
def test_short_quote_is_shown_with_its_sentence(quote, shown):
    """По двум словам не понять, следует ли утверждение из новости. Слишком длинное предложение не показывается."""
    item = {"id": "a", "title": "Торговля в декабре", "published_at": "2026-12-18T10:30:00+00:00", "body": "",
            "summary": "Оборот сетей в 2026 г. вырос на 12%, потому что выросла частота покупок. "
                       + "Средний чек и " * 30}
    reply = json.dumps({"points": [{"text": "Оборот вырос", "news": 1, "quote": quote}]}, ensure_ascii=False)
    assert [point["quote"] for point in ask.checked(reply, "Что с оборотом?", [item])["points"]] == [shown]


@pytest.mark.parametrize("length, shown", [(20, 0), (75, 0), (120, 1), (-1, 1)])
def test_finished_statements_are_shown_while_the_answer_is_written(length, shown):
    """Ответ пишется до полуминуты. Законченное утверждение проверяется сразу, недописанное не показывается."""
    item = {"id": "a", "title": "Ключевая ставка снижена до 14%", "summary": "", "body": "",
            "published_at": "2026-12-18T10:30:00+00:00"}
    points = [{"text": "Ставка снижена", "news": 1, "quote": "ставка снижена"},
              {"text": "Ставка снижена до 14%", "news": 1, "quote": "ставка снижена до 14%"}]
    reply = json.dumps({"points": points, "missing": ""}, ensure_ascii=False)
    found = ask.checked(ask.written(reply[:length]), "Что со ставкой?", [item])
    assert len(found["points"]) == shown + (length < 0) and found["dropped"] == 0


def test_shown_statements_stay_while_the_answer_goes_on(monkeypatch):
    """Скобка внутри цитаты и последняя скобка ответа не стирают утверждение, которое уже на странице."""
    item = {"id": "a", "title": "Ставка снижена, цена {нефти} выросла", "summary": "", "body": "",
            "published_at": "2026-12-18T10:30:00+00:00"}
    points = [{"text": "Ставка снижена", "news": 1, "quote": "ставка снижена"},
              {"text": "Нефть подорожала", "news": 1, "quote": "цена {нефти} выросла"}]
    reply, seen = json.dumps({"points": points, "missing": ""}, ensure_ascii=False), []

    def poll(key, work, wait):
        job = jobs.Job(work)

        def chat(messages):
            for length in range(1, len(reply) + 1):
                job.heard(reply[:length])
                seen.append(len((job.partial or {"points": []})["points"]))
            return reply
        monkeypatch.setattr(check, "make_client",
                            lambda tick, heard: setattr(job, "heard", heard) or SimpleNamespace(chat=chat))
        job.result = work(job)
        return job
    monkeypatch.setattr(check.jobs, "poll", poll)
    monkeypatch.setattr(check, "load", lambda conn, ids: [item])
    check.answer(COMPANY, "Что нового?", ["a"])
    assert seen == sorted(seen) and set(seen) == {0, 1, 2}


def test_month_reviews_answer_only_questions_about_the_past():
    news = [{"title": title} for title in ("Июль 2026: перебои с топливом", "Топливный кризис: итоги июня 2026-го",
                                           "Рынок жилья в 2026 году: итоги года", "Brent подорожала")]
    assert ask.without_reviews("Сколько стоит нефть?", news) == news[2:]
    assert ask.without_reviews("Сколько стоила нефть в июле?", news) == news


def test_quote_with_a_wrong_number_is_found_in_another_news():
    said = ("Brent стоит $90,8", 2, "на отметке $90,8 за баррель")
    assert answers("Почем нефть?", said, said) == ([("Brent стоит $90,8", "fresh")], 0)
    assert answers("Почем нефть?", ("Brent стоит $95", 2, "на отметке $90,8 за баррель")) == ([], 1)


def test_question_without_the_model_is_a_search(client):
    body = client.get("/api/feed/fert", params={"q": "цены на удобрения?"}).json()
    assert "answer" not in body and body["news"][0]["id"] == "b"
    assert ids(client, q="?") == ids(client, q=" ?? ") == []        # вопроса без слов нет


def test_long_feed_keeps_old_news_visible(client):
    """В длинной ленте балл уменьшается медленнее, иначе старые новости различались бы только возрастом."""
    assert "d" not in ids(client) and "d" in ids(client, hours=720)
    assert feed.aged(24).half_life_hours == feed.aged(72).half_life_hours == 48
    assert feed.aged(2160).half_life_hours == 1440
    add_news([("old", "TASS", "Тестагро остановила завод", 24 * 60)])
    news = client.get("/api/feed/fert", params={"hours": 2160}).json()["news"]
    assert [n["id"] for n in news] == ["a", "b", "d", "old"] and news[-1]["score"] > 2       # при 48 часах был бы 0
    assert client.get("/api/feed/fert", params={"hours": 2161}).status_code == 422


def test_health_tells_since_when_news_are_collected(client, monkeypatch):
    monkeypatch.setattr(main, "DENSE", 1)
    add_news([(f"day{i}", "TASS", f"Запись номер {i}", 24 * i) for i in range(4)])
    start = datetime.now(timezone.utc) - timedelta(days=3)
    assert client.get("/api/health").json()["dense_from"] == start.date().isoformat()


def test_reason_of_a_mark_decides_which_facts_lose_weight(client):
    facts = ["term:x", "topic:y"]
    body = {"company_id": "fert", "news_id": "b", "grade": "useless", "facts": facts}

    def weights(reason):
        return client.post("/api/feedback", json=body | {"reason": reason}).json()["weights"]

    assert weights("") == {"term:x": 0.75, "topic:y": 0.75}
    assert weights("sense") == {"term:x": 0.75} and weights("general") == {"topic:y": 0.75}
    assert weights("known") == {}                                      # новость была по делу
    assert [n["reason"] for n in client.get("/api/feed/fert").json()["news"]] == ["", "known"]
    assert client.post("/api/feedback", json=body | {"grade": "useful", "reason": "sense"}).status_code == 200
    assert client.get("/api/feedback/fert").json()["marks"][0]["reason"] == ""       # причина есть только у «неважно»


def test_marks_are_explained(client):
    fact = "term:фосфорные удобрения"
    add_news([("b2", "TASS", "Фосфорные удобрения подешевели в Бразилии", 3)])
    for news_id in ("b", "b2"):
        mark(client, news_id, "useless", [fact])
    mark(client, "a", "useful", ["name"])
    found = client.get("/api/feedback/fert").json()
    assert [m["id"] for m in found["marks"]][0] in ("a", "b2") and len(found["marks"]) == 3
    first = found["facts"][0]
    assert first["key"] == fact and first["grades"] == {"useful": 0, "medium": 0, "useless": 2}
    assert "«фосфорные удобрения»" in first["advice"]
    assert found["facts"][-1]["key"] == "name" and found["facts"][-1]["advice"] == ""      # одной отметки мало


@pytest.mark.parametrize("facts, level, told", [
    ({"topic:x": ("тема: ставка", "ставка", True)}, 2.0, "Связь только через общее"),
    ({"term:x": ("станки", "станок", True)}, 0.01, "в другом смысле"),
    ({"term:x": ("станки", "станок", False)}, 1.0, "только в тексте статьи"),
    ({"term:x": ("станки", "станок", True)}, 1.0, "это фон"),
    ({"term:x": ("станки", "станок", True)}, 2.5, "укажите причину"), ({}, None, "Слов профиля в новости нет")])
def test_supposed_reason_of_useless_mark(facts, level, told):
    facts = {key: {"name": name, "words": [word], "title": title} for key, (name, word, title) in facts.items()}
    assert told in reasons.suppose("useless", facts, level)
