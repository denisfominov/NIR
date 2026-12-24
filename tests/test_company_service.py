"""Профили сервиса: поиск в реестре, черновик, правка и удаление."""
import json

import httpx
import pytest

from backend.company import draft, registry, store
from backend.config import get_settings
from backend.service import companies
from tests.test_feed_api import COMPANY, add_news, client, ids  # noqa: F401 – client подключается как фикстура

ROW = {"id": 7, "inn": "<strong>5904038293</strong>", "shortName": 'ООО "<strong>СТАНКОЗАВОД</strong>"',
       "okved2": "25.62", "region": "ПЕРМСКИЙ", "statusCode": "ACTIVE"}
RECORD = registry.Record("5904038293", 'ООО "СТАНКОЗАВОД"', "Пермский край", True, "25.62", "Обработка изделий")
SITE = "Завод выпускает токарные станки для машиностроения. Закупаем чугунное литье. " * 3


def http(answer):
    return httpx.Client(transport=httpx.MockTransport(answer))


def test_registry_record_has_industry_code_and_region():
    def answer(request):
        if "search" in request.url.path:
            return httpx.Response(200, json={"content": [{**ROW, "statusCode": "INACTIVE", "inn": "1"}, ROW]})
        return httpx.Response(200, json={"okved2": {"id": "25.62", "name": "Обработка изделий"}})
    assert [one.active for one in registry.search("станкозавод", http(answer))] == [True, False]
    assert registry.record("5904038293", http(answer)).activity == "Обработка изделий"
    assert registry.record("5904038293", http(answer)).region == "Пермский край"


def test_registry_falls_back_to_egrul():
    row = {"i": "3528000597", "c": 'ПАО "СЕВЕРСТАЛЬ"', "k": "ul", "rn": "Вологодская область"}
    pages = iter([{"status": "wait"}, {"rows": [row, {"i": "1", "c": "ИП", "k": "fl"}]}])

    def answer(request):
        if request.url.host == "bo.nalog.gov.ru":
            return httpx.Response(200, json={"content": []})
        return httpx.Response(200, json={"t": "x"} if request.method == "POST" else next(pages))
    found = registry.search("3528000597", http(answer))
    assert [(one.title, one.region, one.okved) for one in found] == [('ПАО "СЕВЕРСТАЛЬ"', "Вологодская область", "")]


def test_registry_errors_are_explained():
    captcha = http(lambda request: httpx.Response(200, json={"content": [], "captchaRequired": True}))
    with pytest.raises(registry.RegistryError, match="человек"):
        registry.search("любая", captcha)
    with pytest.raises(registry.RegistryError, match="не отвечает"):
        registry.search("любая", http(lambda request: httpx.Response(500)))


@pytest.mark.parametrize("title, name", [
    ('ООО "КЗ "РОСТСЕЛЬМАШ"', "Ростсельмаш"), ('ПАО "ТМК"', "ТМК"), ('ПАО "ИНТЕР РАО"', "Интер РАО"),
    ('ПАО "ГМК "НОРИЛЬСКИЙ НИКЕЛЬ"', "Норильский Никель"), ('АО "УК "ДОМ"', "УК ДОМ"),
])
def test_name_from_registry(title, name):
    assert registry.tidy(title) == name


@pytest.mark.parametrize("text, region", [
    ("РОСТОВСКАЯ", "Ростовская область"), ("МОСКВА", "Москва"), ("АЛТАЙ", "Алтай (Республика)"),
    ("Чувашская Республика - Чувашия", "Чувашская Республика-Чувашия"), ("СЕВАСТОПОЛЬ", ""),
])
def test_region_from_registry(text, region):
    assert registry.region_of(text) == region


def test_draft_can_be_saved_and_gives_news(client, monkeypatch):  # noqa: F811
    monkeypatch.setattr(registry, "record", lambda inn: RECORD)
    found = client.get(f"/api/draft/{RECORD.inn}").json()
    assert found["name"] == "Станкозавод" and "commodities:metals" in {topic["key"] for topic in found["topics"]}
    assert client.put(f"/api/company/{found['id']}", json=found).json() == {"id": "inn-5904038293"}
    assert {"id": "inn-5904038293", "name": "Станкозавод", "inn": "5904038293", "industry": "Металлы и добыча"} \
        in client.get("/api/companies").json()
    add_news([("m", "TASS", "Выпуск станков вырос", 3)])
    assert [news["id"] for news in client.get("/api/feed/inn-5904038293").json()["news"]] == ["m"]
    assert client.delete("/api/company/inn-5904038293").json() == {"ok": True}
    assert client.get("/api/feed/inn-5904038293").status_code == 404


class Model:
    def chat(self, messages):
        assert "Станкозавод" in messages[1]["content"]
        return json.dumps({"products": [
            {"value": "токарные станки", "terms": ["токарный станок", "я"], "quote": "выпускает токарные станки"},
            {"value": "роботы", "terms": ["робот"], "quote": "выпускает роботов"}],
            "customers": [{"value": "машиностроение", "terms": ["завод"], "quote": "для машиностроения"}],
            "inputs": "нет"})


def test_site_facts_need_quotes():
    facts, dropped = draft.read_site(Model(), "Станкозавод", SITE)
    assert facts["products"] == [{"value": "токарные станки", "source": "site", "terms": ["токарный станок"]}]
    assert dropped == 1 and facts["inputs"] == []


def test_too_general_words_from_site_are_not_searched(client, monkeypatch):  # noqa: F811
    monkeypatch.setattr(draft, "site_text", lambda url: SITE)
    monkeypatch.setattr(companies, "make_client", lambda max_tokens: Model())
    found = client.post("/api/site", json={"name": "Станкозавод", "site": "zavod.example"}).json()
    assert found["facts"]["customers"][0]["terms"] == []                    # «завод» есть в трети новостей теста
    assert found["facts"]["products"][0]["terms"] == ["токарный станок"]
    assert found["dropped"] == 1 and found["source"]["url"] == "https://zavod.example"


def test_site_text_reads_page_about_company(monkeypatch):
    monkeypatch.setattr(draft, "_check", lambda url: None)
    pages = {"/": '<html><body><a href="/about">О компании</a><p>Главная страница завода.</p></body></html>',
             "/about": f"<html><body><article><p>{SITE}</p></article></body></html>"}
    answer = http(lambda request: httpx.Response(200, html=pages[request.url.path]))
    assert draft.site_text("zavod.example", answer).startswith("Завод выпускает токарные станки")


@pytest.mark.parametrize("url", ["http://localhost:8000", "http://127.0.0.1", "http://192.168.0.1", "ftp://ya.ru", "x"])
def test_site_in_local_network_is_not_opened(url):
    with pytest.raises(draft.SiteError):
        draft._check(url)


def test_edited_profile_changes_feed_and_can_be_undone(client):  # noqa: F811
    assert ids(client) == ["a", "b"]
    page = client.get("/api/company/fert").json()
    assert page["origin"] == ""
    profile = page["profile"] | {"products": [{"value": "погода", "terms": ["прогноз погоды"], "source": "user"}]}
    assert client.put("/api/company/fert", json=profile).status_code == 200
    assert "c" in ids(client) and client.get("/api/company/fert").json()["origin"] == "edited"
    saved = json.loads((store.folder() / "fert.json").read_text(encoding="utf-8"))
    assert saved["sources"][-1]["id"] == "user" and store.load_profiles()["fert"] == COMPANY
    client.delete("/api/company/fert")
    assert ids(client) == ["a", "b"] and client.delete("/api/company/fert").status_code == 400


def test_company_can_be_described_by_hand(client):  # noqa: F811
    saved = client.put("/api/company/new", json={"name": "Булочная", "okved": "10.71"}).json()["id"]
    assert saved.startswith("own-") and client.get(f"/api/company/{saved}").json()["name"] == "Булочная"
    assert store.profiles()[saved].sources[0].title == "Указано пользователем"


def test_marks_go_away_with_the_added_company(client):  # noqa: F811
    own = client.put("/api/company/new", json={"name": "Булочная", "okved": "10.71"}).json()["id"]
    for company in (own, "fert"):
        client.post("/api/feedback", json={"company_id": company, "news_id": "a", "grade": "useful"})
    assert client.delete(f"/api/company/{own}").status_code == 200
    assert client.get("/api/health").json()["marks"] == 1


def test_mistakes_in_form_are_explained(client):  # noqa: F811
    profile = client.get("/api/company/fert").json()["profile"]
    answer = client.put("/api/company/fert", json=profile | {"okved": "abc", "name": ""})
    assert answer.status_code == 422
    assert "ОКВЭД" in answer.json()["detail"] and "название – заполнено неверно" in answer.json()["detail"]


def test_phrases_that_match_too_many_news(client, monkeypatch):  # noqa: F811
    monkeypatch.setattr(companies, "COMMON_SHARE", 0.5)
    found = client.post("/api/phrases", json={"phrases": ["тестагро", "завод", "погода"]}).json()
    assert found["news"] == 3 and found["counts"] == {"тестагро": 1, "завод": 1, "погода": 1} and not found["common"]
    monkeypatch.setattr(companies, "COMMON_SHARE", 0.3)
    assert client.post("/api/phrases", json={"phrases": ["завод"]}).json()["common"] == ["завод"]


def test_options_for_form(client):  # noqa: F811
    found = client.get("/api/options").json()
    assert "47" in next(field["codes"] for field in found["okved"] if field["name"] == "Розничная торговля")
    assert "fx" in found["topics"] and "Москва" in found["regions"] and found["countries"]["КИТАЙ"] == "Китай"


def test_user_profiles_are_next_to_the_news_database(client, tmp_path):  # noqa: F811
    assert store.folder() == get_settings().news_db_path.with_name("companies") == tmp_path / "companies"
