"""Профили сервиса: поиск в реестре, черновик, правка и удаление."""
import json
import os
import time
from datetime import date
from functools import partial
from types import SimpleNamespace
from urllib.parse import quote

import httpx
import pytest

from backend import vocabulary
from backend.company import catalog, checko, draft, load, press, registry, store
from backend.config import get_settings
from backend.service import companies, feed, ready
from tests.test_feed_api import COMPANY, add_news, client, ids  # noqa: F401 – client подключается как фикстура

ROW = {"id": 7, "inn": "<strong>5904038293</strong>", "shortName": 'ООО "<strong>СТАНКОЗАВОД</strong>"',
       "okved2": "25.62", "region": "ПЕРМСКИЙ", "statusCode": "ACTIVE"}
RECORD = registry.Record("5904038293", 'ООО "СТАНКОЗАВОД"', "Пермский край", True, "25.62", "Обработка изделий")
SITE = "Завод выпускает токарные станки для машиностроения, поставляет их в Китай и верфям Пермского края. " * 3


def profile_only(answer: dict) -> dict:
    """Профиль без подсказок форме, их страница убирает перед сохранением."""
    return {key: value for key, value in answer.items() if key not in ("article", "site", "hint", "offers")}


def http(answer):
    return httpx.Client(transport=httpx.MockTransport(answer))


def test_registry_record_has_industry_code_and_region():
    def answer(request):
        if "search" in request.url.path:
            return httpx.Response(200, json={"content": [{**ROW, "statusCode": "INACTIVE", "inn": "7740000076"}, ROW]})
        return httpx.Response(200, json={"okved2": {"id": "25.62", "name": "Обработка изделий"}})
    assert [one.active for one in registry.search("станкозавод", http(answer))[0]] == [True, False]
    assert registry.record("5904038293", http(answer)).activity == "Обработка изделий"
    assert registry.record("5904038293", http(answer)).region == "Пермский край"


def test_registry_falls_back_to_egrul():
    row = {"i": "3528000597", "c": 'ПАО "СЕВЕРСТАЛЬ"', "k": "ul", "rn": "Вологодская область"}
    pages = iter([{"status": "wait"}, {"rows": [row, {"i": "1", "c": "ИП", "k": "fl"}]}])

    def answer(request):
        if request.url.host == "bo.nalog.gov.ru":
            return httpx.Response(200, json={"content": []})
        return httpx.Response(200, json={"t": "x"} if request.method == "POST" else next(pages))
    found, complete = registry.search("3528000597", http(answer))
    assert complete and len(found) == 1
    assert (found[0].title, found[0].region, found[0].okved) == ('ПАО "СЕВЕРСТАЛЬ"', "Вологодская область", "")


def test_words_of_the_query_matter_more_than_the_form():
    """ЕГРЮЛ находит Сбербанк по полному названию «Сбербанк России», и он стоял первым по запросу «Обувь России»."""
    found = [registry.Record("1", "ПАО СБЕРБАНК", "", True), registry.Record("2", 'ООО "ОБУВЬ"', "", True),
             registry.Record("3", 'АО "ОБУВЬ РОССИИ"', "", False)]
    assert [one.inn for one in sorted(found, key=partial(registry._order, "обувь россии"))] == ["2", "1", "3"]


def test_company_is_found_among_namesakes():
    row = {"k": "ul", "rn": "Москва"}
    rows = {"a": [{**row, "i": "7712040126", "c": 'АО "СТАНКОЗАВОД"', "e": "2020"},
                  {**row, "i": "7718560636", "c": 'ООО "СТАНКОЗАВОД"'}],
            "b": [{**row, "i": "7708004767", "c": 'ПАО "СТАНКОЗАВОД"'},
                  {**row, "i": "7702060116", "c": 'ПАО "СОВКОМФЛОТ"'},     # по запросу «ПАО S7» ЕГРЮЛ дает любые ПАО
                  {**row, "i": "0000000000", "c": 'ПАО "СТАНКОЗАВОД"'}]}

    def answer(request):
        if request.url.host == "bo.nalog.gov.ru":
            return httpx.Response(200, json={"content": [{**ROW, "shortName": 'ООО "СТАНКОЗАВОД-СЕРВИС"'}]})
        if request.method == "POST":
            return httpx.Response(200, json={"t": "b" if quote("ПАО") in request.content.decode() else "a"})
        return httpx.Response(200, json={"rows": rows[request.url.path[-1]]})
    assert [one.title for one in registry.search("Станкозавод", http(answer))[0]] == [
        'ПАО "СТАНКОЗАВОД"', 'ООО "СТАНКОЗАВОД"', 'ООО "СТАНКОЗАВОД-СЕРВИС"', 'АО "СТАНКОЗАВОД"']


@pytest.mark.parametrize("asked", ["    ", "!!!", "0000000000", "5904038294", "500100732259"])
def test_impossible_query_is_not_sent_to_registry(client, monkeypatch, asked):  # noqa: F811
    monkeypatch.setattr(registry, "search", lambda query: pytest.fail("запрос ушел в реестр"))
    assert isinstance(client.get("/api/registry", params={"q": asked}).json()["detail"], str)


@pytest.mark.parametrize("asked", ["5904038293", " 59 0403 8293", "ИНН: 5904038293", "5904-038-293",
                                   "ИНН/КПП 5904038293/590401001"])
def test_copied_inn_is_understood(client, monkeypatch, asked):  # noqa: F811
    """Раньше ИНН с пробелами искался как название и находил посторонние компании."""
    queries = []
    monkeypatch.setattr(registry, "search", lambda query: (queries.append(query) or [RECORD], True))
    found = client.get("/api/registry", params={"q": asked}).json()
    assert queries == ["5904038293"] and len(found["found"]) == 1 and found["articles"] == []


def test_known_company_is_shown_with_its_checked_industry(client, monkeypatch):  # noqa: F811
    monkeypatch.setattr(store, "load_profiles", lambda folder=None: {} if folder else {
        "fert": COMPANY.model_copy(update={"inn": RECORD.inn, "okved": "47.11"})})
    monkeypatch.setattr(registry, "search", lambda query: ([RECORD], True))
    found = client.get("/api/registry", params={"q": RECORD.inn}).json()["found"][0]
    assert found["company"] == "fert" and found["industry"] == "Розничная торговля"


def test_registry_errors_are_explained(monkeypatch):
    refusal = httpx.Response(400, json={"ERRORS": {"captchaSearch": ["Требуется ввести цифры с картинки"]}})
    limited = http(lambda request: refusal if request.method == "POST" else httpx.Response(200, json={"content": []}))
    with pytest.raises(registry.RegistryError, match="ограничил"):
        registry.search("любая", limited)
    monkeypatch.setattr(registry, "_from_bfo", lambda http, query: [RECORD])
    assert registry.search("любая", limited) == ([RECORD], False)
    monkeypatch.undo()
    with pytest.raises(registry.RegistryError, match="не отвечает"):
        registry.search("любая", http(lambda request: httpx.Response(500)))


@pytest.mark.parametrize("title, name", [
    ('ООО "КЗ "РОСТСЕЛЬМАШ"', "Ростсельмаш"), ('ПАО "ТМК"', "ТМК"), ('ПАО "ИНТЕР РАО"', "Интер РАО"),
    ('ПАО "ГМК "НОРИЛЬСКИЙ НИКЕЛЬ"', "Норильский Никель"), ('АО "УК "ДОМ"', "УК ДОМ"),
    ('МКПАО "ХЭДХАНТЕР"', "Хэдхантер"), ('ООО "АБРАУ-ДЮРСО"', "Абрау-Дюрсо"),
    ('ООО "РОСТОВ-НА-ДОНУ-ИНВЕСТ"', "Ростов-на-Дону-Инвест"), ('ГУП РК "ВОДА КРЫМА"', "Вода Крыма"),
    ('АНО "ШКОЛА 21"', "Школа 21"), ('ФГБУ "ГИДРОМЕТЦЕНТР РОССИИ"', "Гидрометцентр России"), ('АО "ТАИФ"', "ТАИФ"),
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
    found = profile_only(client.get(f"/api/draft/{RECORD.inn}").json())
    assert found["name"] == "Станкозавод" and "commodities:metals" in {topic["key"] for topic in found["topics"]}
    assert client.put(f"/api/company/{found['id']}", json=found).json() == {"id": "inn-5904038293"}
    saved = next(c for c in client.get("/api/companies").json() if c["id"] == "inn-5904038293")
    assert (saved["name"], saved["inn"], saved["industry"]) == ("Станкозавод", "5904038293", "Металлы и добыча")
    add_news([("m", "TASS", "Выпуск станков вырос", 3)])
    assert [news["id"] for news in client.get("/api/feed/inn-5904038293").json()["news"]] == ["m"]
    assert client.delete("/api/company/inn-5904038293").json() == {"ok": True}
    assert client.get("/api/feed/inn-5904038293").status_code == 404


class Model:
    def chat(self, messages):
        assert "Станкозавод" in messages[1]["content"]
        return json.dumps({"products": [
            {"value": "токарные станки", "terms": ["токарный станок", "токарные", "я"],
             "quote": "выпускает токарные станки"},
            {"value": "роботы", "terms": ["робот"], "quote": "выпускает роботов"}],
            "customers": [{"value": "машиностроение", "terms": ["завод"], "quote": "для машиностроения"},
                          {"value": "заводы", "terms": [], "quote": "Завод выпускает"}],
            "markets": [{"value": "Китай", "terms": ["Китай"], "quote": "поставляет их в Китай"},
                        {"value": "Пермский край", "terms": ["Пермь"], "quote": "верфям Пермского края"},
                        {"value": "судостроение", "terms": ["верфь"], "quote": "и верфям"}],
            "inputs": "нет"})


def test_site_facts_need_quotes():
    facts, dropped = draft.read_site(Model(), "Станкозавод", SITE)
    assert facts["products"] == [
        {"value": "токарные станки", "source": "site", "terms": ["токарные станки", "токарный станок"]}]
    assert dropped == 1 and facts["inputs"] == []


def test_fact_named_in_the_text_needs_no_exact_quote():
    class Skipping:
        def chat(self, messages):
            return json.dumps({"products": [{"value": value, "terms": [], "quote": f"Завод выпускает {value}"}
                                            for value in ("прессы", "роботы")]})

    facts, dropped = draft.read_site(Skipping(), "Станкозавод", "Завод выпускает станки, ножницы и прессы.")
    assert [fact["value"] for fact in facts["products"]] == ["прессы"] and dropped == 1


@pytest.mark.parametrize("value, terms, phrases", [
    ("малый и средний бизнес", ["малый", "средний"], ["малый и средний бизнес"]),
    ("электронная подпись", ["подпись", "ЭЦП"], ["электронная подпись", "ЭЦП"]),
    ("Вакцины", ["вакцины", "Вакцины"], ["вакцины"]),
    ("крупы и хлопья", ["крупы", "хлопья"], ["крупы и хлопья", "крупы", "хлопья"]),
    ("оборудование для добычи нефти и газа", ["буровая установка"], ["буровая установка"]),
])
def test_search_phrases_are_not_torn(value, terms, phrases):
    assert draft._phrases({"value": value, "terms": terms}) == phrases


def test_facts_from_site(client, monkeypatch):  # noqa: F811
    monkeypatch.setattr(draft, "site_text", lambda url: SITE)
    monkeypatch.setattr(companies, "make_client", lambda **settings: Model())
    monkeypatch.setattr(companies, "COMMON_FROM", 0)
    found = client.post("/api/site", json={"name": "Станкозавод", "site": "zavod.example"}).json()
    assert found["facts"]["products"][0]["terms"] == ["токарные станки", "токарный станок"]
    assert [fact["terms"] for fact in found["facts"]["customers"]] == [["машиностроение"]]    # «завод» слишком общее
    assert [fact["value"] for fact in found["facts"]["markets"]] == ["судостроение"]
    assert found["countries"] == ["КИТАЙ"] and found["operating_regions"] == ["Пермский край"]
    assert found["dropped"] == 2 and found["sources"][0]["url"] == "https://zavod.example"


def test_country_among_suppliers_is_a_place(client, monkeypatch):  # noqa: F811
    """По поставщику «Индия» нашлись бы все новости об Индии, у стран в профиле есть свое поле."""
    text = "Лекарства поставляют Индия и заводы Германии."

    class Reader:
        def chat(self, messages):
            return json.dumps({"suppliers": [{"value": value, "terms": [value], "quote": value}
                                             for value in ("Индия", "заводы Германии")]})
    monkeypatch.setattr(companies, "make_client", lambda **settings: Reader())
    found = client.post("/api/site", json={"name": "Аптека", "site": "", "report": text}).json()
    assert found["countries"] == ["ИНДИЯ"]
    assert [fact["value"] for fact in found["facts"]["suppliers"]] == ["заводы Германии"]


def test_one_phrase_belongs_to_one_fact():
    """«Тарифы» искали бы три факта сразу, а «грузовые автомобили» уже есть в форме в единственном числе."""
    def fact(value, *terms):
        return {"value": value, "source": "site", "terms": [value, *terms]}
    facts = {"products": [fact("сотовая связь", "тарифы"), fact("тарифы"), fact("роуминг", "тариф"),
                          fact("грузовые автомобили")], "inputs": [fact("Роуминг")]}
    assert companies.distinct(facts, ["грузовой автомобиль"]) == {
        "products": [fact("сотовая связь", "тарифы"), fact("роуминг")], "inputs": []}


def test_fact_from_two_sources_is_one_row():
    site = {"value": "товары для дома", "source": "site", "terms": ["товары для дома"]}
    article = {"value": "Товары для дома", "source": "wiki", "terms": ["Товары для дома", "посуда"]}
    assert companies.distinct({"products": [site, article]}) == {
        "products": [{**site, "terms": ["товары для дома", "посуда"]}]}


@pytest.mark.parametrize("market", ["Азия", "страны СНГ", "рынки Европы"])
def test_continents_are_not_markets(market):
    assert draft.split_places([{"value": market, "source": "site", "terms": [market]}]) == ([], [], [])


def test_text_can_be_pasted_when_site_refuses(client, monkeypatch):  # noqa: F811
    refusal = http(lambda request: httpx.Response(403))
    monkeypatch.setattr(draft, "_check", lambda url: None)
    monkeypatch.setattr(draft.httpx, "Client", lambda **settings: refusal)
    monkeypatch.setattr(companies, "make_client", lambda **settings: Model())
    question = {"name": "Станкозавод", "site": "zavod.example"}
    answer = client.post("/api/site", json=question)
    assert answer.status_code == 502 and "код 403" in answer.json()["detail"]
    assert client.post("/api/site", json=question | {"text": SITE}).json()["facts"]["products"]


def test_scripted_menu_and_slow_site_do_not_hide_the_text(monkeypatch):
    """На главной нет ссылок, потому что меню рисует скрипт, и сайт отвечает только со второго раза."""
    monkeypatch.setattr(draft, "_check", lambda url: None)
    asked = []

    def answer(request):
        asked.append(request.url.path)
        if len(asked) == 1:
            raise httpx.ConnectTimeout("нет ответа")
        if request.url.path == "/company/":
            return httpx.Response(200, html=f"<html><body><article><p>{SITE}</p></article></body></html>")
        return httpx.Response(200 if request.url.path == "/" else 404, html="<html><body><div></div></body></html>")
    assert draft.site_text("zavod.example/", http(answer)).startswith("Завод выпускает токарные станки")


def test_untrusted_certificate_is_explained(monkeypatch):
    monkeypatch.setattr(draft, "_check", lambda url: None)

    def refuse(request):
        raise httpx.ConnectError("[SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed")
    with pytest.raises(draft.SiteError, match="сертификату"):
        draft.site_text("zavod.example", http(refuse))


def test_site_text_reads_page_about_company(monkeypatch):
    monkeypatch.setattr(draft, "_check", lambda url: None)
    pages = {"/": '<html><body><a href="/about">О компании</a><p>Главная страница завода.</p></body></html>',
             "/about": f"<html><body><article><p>{SITE}</p></article></body></html>"}
    answer = http(lambda request: httpx.Response(200, html=pages[request.url.path]))
    assert draft.site_text("zavod.example", answer).startswith("Завод выпускает токарные станки")
    pages = {"/": f'<html><body><a href="/about">О компании</a><article><p>{SITE}</p></article></body></html>'}
    broken = http(lambda request: httpx.Response(200 if request.url.path in pages else 404,
                                                 html=pages.get(request.url.path, "")))
    assert "токарные станки" in draft.site_text("zavod.example", broken)        # страница о компании не открылась


def test_broken_link_on_a_site_does_not_hide_the_text(monkeypatch):
    monkeypatch.setattr(draft, "_check", lambda url: None)
    page = f'<html><body><a href="http://[broken">Партнеры</a><a href="/about">О нас</a><p>{SITE}</p></body></html>'
    assert "токарные станки" in draft.site_text("zavod.example", http(lambda request: httpx.Response(200, html=page)))
    monkeypatch.undo()
    with pytest.raises(draft.SiteError, match="Проверьте адрес"):
        draft.site_text("http://[zavod")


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
    assert "user" in [source["id"] for source in saved["sources"]] and store.load_profiles()["fert"] == COMPANY
    client.delete("/api/company/fert")
    assert ids(client) == ["a", "b"] and client.delete("/api/company/fert").status_code == 400


def test_company_can_be_described_by_hand(client):  # noqa: F811
    saved = client.put("/api/company/new", json={"name": "Булочная", "okved": "10.71"}).json()["id"]
    assert client.put("/api/company/new", json={"name": "  ", "okved": "10.71"}).status_code == 422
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
    found = client.post("/api/phrases", json={"phrases": ["тестагро", "завод", "погода"]}).json()
    assert found == {"counts": {"тестагро": 1, "завод": 1, "погода": 1}, "common": []}     # новостей пока мало
    general = client.post("/api/phrases", json={"phrases": ["выручки", "рост выручки", "приложения"]})
    general = general.json()["common"]
    assert general == ["выручки", "приложения"]        # общее слово не ищется, даже если пока ни разу не встретилось
    monkeypatch.setattr(companies, "COMMON_FROM", 0)
    assert client.post("/api/phrases", json={"phrases": ["завод", "верфь"]}).json()["common"] == ["завод"]
    profile = {"name": "Булочная", "okved": "10.71",
               "products": [{"value": "хлеб", "terms": ["завод", "верфь"], "source": "user"}]}
    saved = client.put("/api/company/new", json=profile).json()["id"]
    assert store.profiles()[saved].products[0].terms == ["верфь"]


def test_options_for_form(client):  # noqa: F811
    found = client.get("/api/options").json()
    shops = next(field for field in found["okved"] if field["name"] == "Розничная торговля")
    assert "47" in shops["codes"] and "real_estate" not in shops["topics"] and shops["topics"]
    assert "fx" in found["topics"] and "Москва" in found["regions"] and found["countries"]["КИТАЙ"] == "Китай"
    machines = next(field for field in found["okved"] if field["name"] == "Машиностроение и станки")
    assert machines["codes"][0] == "28" and "public_procurement" in machines["topics"]      # не металлургия


def test_topics_of_a_neighbour_industry_are_not_suggested():
    """Химия и медицина в словаре – одна отрасль, но цены на нефть аптекам не нужны, а законы о лекарствах – заводу."""
    assert "commodities:oil_gas" in catalog.topics("20.15") and "commodities:oil_gas" not in catalog.topics("21.20")
    assert "tourism" in catalog.topics("55.10") and "tourism" not in catalog.topics("56.10")
    assert "healthcare_regulation" in catalog.topics("21.20") and "healthcare_regulation" not in catalog.topics("20.15")


def test_broken_profile_does_not_stop_the_service(client, caplog):  # noqa: F811
    """Запись оборвалась или формат сменился: остальные компании открываются, исправленная – с исходным профилем."""
    store.folder().mkdir(exist_ok=True)
    (store.folder() / "own-1.json").write_text('{"id": "own-1", "name": "Обор', encoding="utf-8")
    (store.folder() / "fert.json").write_text('{"id": "fert"}', encoding="utf-8")
    assert [one["name"] for one in client.get("/api/companies").json()] == ["Тестагро"]
    assert client.get("/api/feed/fert").status_code == 200
    told = [record.args[0] for record in caplog.records if "не прочитан" in record.msg]
    assert sorted(told) == ["fert.json", "own-1.json"]
    store.save(COMPANY)
    assert store.origin("fert") == "edited" and not list(store.folder().glob("*.part"))


def test_interrupted_writing_keeps_the_old_file(tmp_path, monkeypatch):
    saved = tmp_path / "m5.pkl"
    store.write_whole(saved, b"old")

    def interrupted(path, content):
        path.open("wb").close()
        raise OSError("место кончилось")
    monkeypatch.setattr(type(saved), "write_bytes", interrupted)
    with pytest.raises(OSError):
        store.write_whole(saved, b"new")
    assert saved.read_bytes() == b"old"


def test_user_profiles_are_next_to_the_news_database(client, tmp_path):  # noqa: F811
    assert store.folder() == get_settings().news_db_path.with_name("companies") == tmp_path / "companies"


def test_competitors_come_from_the_catalog_until_the_user_names_them(client):  # noqa: F811
    known = [fact["value"] for fact in catalog.competitors(["28.41"], ["Пумори"])]
    assert "Станкомашкомплекс" in known and "Пумори" not in known       # сама компания себе не конкурент
    assert catalog.competitors(["99.99"], ["Тестагро"]) == []
    page = client.get("/api/company/fert").json()
    first = page["competitors"][0]
    assert first["key"].startswith("rival:") and store.load_profiles()["fert"].competitors is None
    add_news([("r", "TASS", f"{first['text']} запустил новый цех", 1)])
    found = {n["id"]: n for n in client.get("/api/feed/fert").json()["news"]}
    assert found["r"]["why"][0]["reason"] == f"конкурент {first['text']}" and found["r"]["level"] == "business"
    client.put("/api/company/fert", json=page["profile"] | {"competitors": []})       # пользователь убрал всех
    assert "r" not in ids(client) and client.get("/api/company/fert").json()["competitors"] == []


def test_competitors_are_not_guessed_when_only_a_wide_sphere_is_known():
    """Код 23 – первый у сферы «Строительство»: застройщику доставались конкуренты цементных заводов."""
    assert catalog.competitors(["23"], ["Самолет"]) == []
    assert {fact["value"] for fact in catalog.competitors(["41.20"], ["Самолет"])} > {"ПИК", "ЛСР"}
    assert catalog.competitors(["23.51"], [])[0]["value"] == "Цемрос"         # код из реестра называет дело точно
    assert catalog.competitors(["07.2"], [])[0]["value"] == "Норникель"       # золото – часть цветной металлургии


def test_catalog_covers_every_field_of_activity():
    okved = [entry["okved"][0] for section in ("industries", "branches")
             for entry in vocabulary.load()[section].values()]
    for code in okved:
        assert set(catalog.options(catalog.field(code))) == {"products", "inputs", "customers", "suppliers"}, code
    assert catalog.field("28.41") == "machinery" and catalog.field("") == ""


def test_draft_is_filled_with_typical_facts(client, monkeypatch):  # noqa: F811
    monkeypatch.setattr(registry, "record", lambda inn: registry.Record(inn, 'ООО "СТАН"', "", True, "46.62",
                                                                        "Торговля оптовая станками"))
    found = profile_only(client.get("/api/draft/5904038293").json())
    assert [fact["value"] for fact in found["products"]] == ["станки", "режущий инструмент"][:len(found["products"])]
    assert found["inputs"] and found["suppliers"] and {fact["source"] for fact in found["inputs"]} == {"industry"}
    found["sources"] = found["sources"][:1]            # выбранное из списка форма присылает без записи об источнике
    saved = client.put(f"/api/company/{found['id']}", json=found).json()["id"]
    assert [source.id for source in store.profiles()[saved].sources] == ["registry", "industry"]


@pytest.mark.parametrize("okved, activity, products", [
    ("10.51.3", "Производство сыра и сырных продуктов", ["сыр"]),
    ("27.32", "Производство прочих проводов и кабелей", ["кабели и провода"]),
    ("15.20", "Производство обуви", ["обувь"]), ("42.11", "Строительство автомобильных дорог", ["дороги и мосты"]),
    ("08.11", "Добыча декоративного камня", []),
    ("06.10", "Добыча сырой нефти и нефтяного (попутного) газа", ["нефть"])])
def test_product_is_known_by_its_own_words(okved, activity, products):
    """По слову «производство» обувной фабрике доставались бумага, ткани и одежда."""
    assert [fact["value"] for fact in catalog.typical(okved, activity)["products"]] == products


def test_site_without_inn_is_only_a_guess(monkeypatch):
    monkeypatch.setattr(draft, "_check", lambda url: None)
    assert draft.guess_sites("Завод Щит") == ["https://zavodschit.ru", "https://zavodschit.com",
                                              "https://zavod-schit.ru", "https://zavod-schit.com"]

    def answer(request):
        if request.url.host == "stan.com":
            page = "ИНН 5904038293" if request.url.path == "/contacts" else '<a href="/contacts">Контакты</a>'
            return httpx.Response(200, html=f"<html><body>{page}</body></html>")
        return httpx.Response(200, html="<html><head><title>«Стан» – станки</title></head><body>ИНН 1</body></html>")
    assert draft.find_site("Стан", "5904038293", http(answer)) == ("https://stan.com", True)
    assert draft.find_site("Стан", "7700000000", http(answer)) == ("https://stan.ru", False)
    assert draft.find_site("Станок", "7700000000", http(answer)) == ("", False)
    assert draft.find_site("Группа Стан", "7700000000", http(answer), old="http://www.stan.net/")[0] == ""
    assert draft.find_site("Группа Стан", "5904038293", http(answer), old="http://www.stan.net/")[1]


def test_site_is_searched_again_when_its_address_is_gone(client, monkeypatch):  # noqa: F811
    monkeypatch.setattr(draft, "find_site", lambda name, inn, old: ("https://new.example", False))
    asked = {"name": "Стан", "inn": "5904038293", "known": "https://old.example"}
    monkeypatch.setattr(draft, "_check", lambda url: None)
    assert client.get("/api/find-site", params=asked).json() == {"site": "https://old.example", "sure": True}

    def refuse(url):
        raise draft.SiteError("Такого сайта нет.")
    monkeypatch.setattr(draft, "_check", refuse)
    assert client.get("/api/find-site", params=asked).json() == {"site": "https://new.example", "sure": False}


def test_long_site_is_read_in_parts():
    class Counting:
        parts = []

        def chat(self, messages):
            self.parts.append(messages[1]["content"])
            return json.dumps({"products": [{"value": "станки", "terms": [], "quote": "станки"}]})

    facts, _ = draft.read_site(Counting(), "Стан", "станки " * 1000)
    assert len(Counting.parts) == 2 and [fact["value"] for fact in facts["products"]] == ["станки"]


def test_checko_gives_site_products_and_customers(client, monkeypatch):  # noqa: F811
    asked = []

    def answer(request):
        question = json.loads(request.content)
        asked.append((request.url.path, question.get("role")))
        assert question["key"] == "ключ" and "key" not in str(request.url)
        if request.url.path == "/v2/company":
            return httpx.Response(200, json={"data": {"Контакты": {"ВебСайт": "stan.example", "Тел": ["1"]},
                                                      "ОКВЭДДоп": [{"Код": "28.99", "Наим": "Производство роботов"}]}})
        name = "Поставка токарных станков" if question["role"] == "supplier" else "Подшипники шариковые"
        rows = [{"Цена": 5, "Заказ": {"НаимСокр": 'АО "ВЕРФЬ"'}, "Объекты": [{"Наим": name}]}]
        return httpx.Response(200, json={"data": {"ЗапВсего": 1, "Записи": rows}})
    fake = http(answer)
    monkeypatch.setattr(get_settings(), "checko_api_key", "ключ")
    monkeypatch.setattr(checko, "CARDS", {})
    monkeypatch.setattr(checko, "httpx", SimpleNamespace(Client=lambda **settings: fake, HTTPError=httpx.HTTPError))
    monkeypatch.setattr(registry, "record", lambda inn: RECORD)
    found = profile_only(client.get(f"/api/draft/{RECORD.inn}").json())
    assert [fact["value"] for fact in found["products"]] == ["станки", "промышленные роботы"]
    assert [fact["value"] for fact in found["customers"]] == ["Верфь"]
    assert [fact["value"] for fact in found["inputs"]] == ["подшипники"]
    assert {fact["source"] for fact in found["suppliers"]} == {"industry"}
    site = client.get("/api/find-site", params={"name": "Стан", "inn": RECORD.inn, "okved": RECORD.okved}).json()
    assert site == {"site": "stan.example", "sure": True} and len(asked) == 3    # второй раз Чекко не спрашивается
    assert client.put(f"/api/company/{found['id']}", json=found).status_code == 200


def test_profile_is_built_without_checko(monkeypatch):
    assert checko.card("5904038293", "25.62") == {}
    monkeypatch.setattr(get_settings(), "checko_api_key", "ключ")
    broken = http(lambda request: httpx.Response(402, json={"meta": {"status": "error"}}))
    assert checko.card("5904038293", "25.62", broken) == {} and not checko.CARDS


def test_activity_comes_from_checko_when_registry_has_none(client, monkeypatch):  # noqa: F811
    record = registry.Record("5904038293", 'АО "СТАН"', "", True)
    monkeypatch.setattr(registry, "record", lambda inn: record)
    assert client.get("/api/draft/5904038293").json()["inputs"] == []     # отрасль неизвестна, подставлять нечего
    monkeypatch.setattr(checko, "card", lambda *question: {
        "okved": "28.41", "activity": "Производство станков", "site": "", "facts": {}})
    found = client.get("/api/draft/5904038293").json()
    assert found["okved"] == "28.41" and found["description"] == "Производство станков" and found["inputs"]


def test_unconfirmed_facts_weigh_less(client):  # noqa: F811
    fact = {"value": "подшипники", "source": "industry", "terms": ["подшипники"]}
    profile = {"name": "Стан", "okved": "28.41", "inputs": [fact], "sources": []}
    add_news([("m", "TASS", "Подорожали подшипники", 3)])

    def score(source):
        cid = client.put("/api/company/new", json=profile | {"inputs": [fact | {"source": source}]}).json()["id"]
        return client.get(f"/api/feed/{cid}").json()["news"][0]["score"]
    assert score("industry") < score("user")
    assert not any(map(feed.guess_weights, load.load_profiles().values()))    # эксперимента это не касается


def test_values_of_a_saved_profile_appear_in_ready_lists(client, monkeypatch):  # noqa: F811
    def fact(value):
        return {"value": value, "source": "site", "terms": [value]}
    facts = {"products": [fact("Лазерные резаки"), fact("станок")], "inputs": [fact("эпоксидная смола")],
             "markets": [fact("частные мастерские")], "customers": [fact("о" * 61)], "suppliers": []}
    monkeypatch.setattr(draft, "read_site", lambda *question: (facts, 0))
    body = {"name": "Стан", "site": "stan.example", "text": "о компании"}
    assert client.post("/api/site", json=body).status_code == 200
    added = client.get("/api/options").json()["added"]
    assert not any(added.values())                     # черновик еще никто не проверил
    company = client.get("/api/company/fert").json()["profile"]
    for _ in range(2):                                 # повторное сохранение повторов в списке не дает
        ready_made = {**company, **facts, "sources": [*company["sources"], draft.site_source("stan.example")]}
        assert client.put("/api/company/fert", json=ready_made).status_code == 200
    added = client.get("/api/options").json()["added"]
    assert {group: [one["value"] for one in found] for group, found in added.items()} == {
        "products": ["Лазерные резаки"], "inputs": ["эпоксидная смола"], "markets": ["частные мастерские"],
        "customers": [], "suppliers": []}              # «станки» в справочнике есть, слишком длинное не запоминается
    assert added["inputs"][0]["terms"] == ["эпоксидная смола"]


def test_ready_value_is_known_in_another_form_and_stays_removed(client):  # noqa: F811
    def values():
        return [one["value"] for one in client.get("/api/options").json()["added"]["suppliers"]]

    def remember(*names):
        ready.remember({"suppliers": [{"value": name, "terms": [name]} for name in names]})
    remember("производители стройсмесей", "строительных смесей производители", "медные рудники",
             "сеть «Ромашка» (куплена в 2025 году)")     # сведение об одной компании другим не предлагается
    assert values() == ["производители стройсмесей", "медные рудники"]
    assert client.post("/api/ready/forget", json={"group": "suppliers", "value": "медные рудники"}).status_code == 200
    remember("Медный рудник")                          # убранное следующая сборка профиля не возвращает
    assert values() == ["производители стройсмесей"]


def test_abbreviation_needs_a_word_after_it():
    assert ready.key_of("сельхозтехника") == ready.key_of("сельскохозяйственная техника")
    assert [ready._full(word) for word in ("медведь", "госпиталь", "специалист")] == [["медведь"], ["госпиталь"],
                                                                                      ["специалист"]]


def test_profile_shows_when_it_was_checked(client):  # noqa: F811
    path = "/api/company/fert"
    profile = client.get(path).json()
    assert profile["checked"] == "2026-12-14"          # дата справочника, из которого взяты конкуренты, не считается
    client.put(path, json=profile["profile"])          # сохранение в форме – это проверка
    assert client.get(path).json()["checked"] == date.today().isoformat() and not client.get(path).json()["old"]
    year_ago = time.time() - 365 * 24 * 3600
    os.utime(store.folder() / "fert.json", (year_ago, year_ago))
    assert client.get(path).json()["old"]


def test_facts_come_from_news_and_every_source_is_reported(client, monkeypatch):  # noqa: F811
    """Сайт закрыт для программ, вторая страница открылась, а «Тестагро» названа в заголовках двух новостей."""
    def page(url):
        if url == "zavod.example":
            raise draft.SiteError("Сайт не отдает страницы программам (код 403).")
        return "Компания продает карбамид, экспорт в Казахстан"

    class Reader:
        def chat(self, messages):
            text = messages[1]["content"]
            fact = "карбамид" if "карбамид" in text else "завод" if "Новости о компании:" in text else ""
            return json.dumps({"products": [{"value": fact, "terms": [], "quote": fact}] if fact else [],
                               "markets": [{"value": "Казахстан", "terms": [], "quote": "Казахстан"}]})
    monkeypatch.setattr(draft, "site_text", page)
    monkeypatch.setattr(companies, "make_client", lambda **settings: Reader())
    found = client.post("/api/site", json={"name": "Тестагро", "site": "zavod.example, portal.example"}).json()
    assert {fact["value"]: fact["source"] for fact in found["facts"]["products"]} == {"карбамид": "site2",
                                                                                       "завод": "news"}
    assert [(one["facts"], bool(one["problem"])) for one in found["read"]] == [(0, True), (2, False), (1, False)]
    assert [source["id"] for source in found["sources"]] == ["site2", "news"] and "403" in found["problem"]
    monkeypatch.setattr(registry, "record", lambda inn: RECORD)
    body = profile_only(client.get(f"/api/draft/{RECORD.inn}").json())
    body |= {
        "products": [{key: fact[key] for key in ("value", "source", "terms")} for fact in found["facts"]["products"]],
        "sources": body["sources"] + found["sources"]}
    assert client.put(f"/api/company/{body['id']}", json=body).status_code == 200
    saved = client.get(f"/api/company/{body['id']}").json()["profile"]
    assert {fact["source"] for fact in saved["products"]} == {"site2", "news"}


def test_only_news_naming_the_company_in_the_title_are_read():
    news = [{"title": title, "summary": "Анонс", "body": "Статья " * 100, "published_at": at} for title, at in
            (("Склад открыл «Магнит»", "2026-12-01"), ("Дешевый магнит на холодильник", "2026-12-02"),
             ("Сеть «Магнит» растет", "2026-12-03"), ("Рынок еды", "2026-12-04"))]
    text = press.about(["Магнит"], news).splitlines()
    assert [line.split(".")[0] for line in text] == ["Сеть «Магнит» растет", "Склад открыл «Магнит»"]
    assert max(map(len, text)) < press.START + 30


def test_site_map_replaces_scripted_menu(monkeypatch):
    monkeypatch.setattr(draft, "_check", lambda url: None)
    pages = {"/": "<html><body><div></div></body></html>",
             "/sitemap.xml": "<urlset><url><loc>https://zavod.example/ru/products/</loc></url></urlset>",
             "/ru/products/": f"<html><body><article><p>{SITE}</p></article></body></html>"}
    answer = http(lambda request: httpx.Response(200 if request.url.path in pages else 404,
                                                 html=pages.get(request.url.path, "")))
    assert "токарные станки" in draft.site_text("zavod.example", answer)


def test_activity_comes_from_the_register_extract(client, monkeypatch):  # noqa: F811
    """Код из выписки берется, если в отчетности его нет или по нему не видно, чем занимается компания."""
    for okved, asked in (("", 1), ("70.10", 1), ("25.62", 0)):
        calls = []
        record = registry.Record("5904038293", 'АО "СТАН"', "", True, okved, "Обработка изделий" if okved else "")
        monkeypatch.setattr(registry, "record", lambda inn, record=record: record)
        monkeypatch.setattr(registry, "activities", lambda inn, calls=calls: calls.append(inn) or [
            ("28.41", "Производство станков"), ("46.62", "Торговля станками")])
        found = client.get("/api/draft/5904038293").json()
        assert found["okved"] == ("28.41" if asked else "25.62") and len(calls) == asked
        assert ("выписки ЕГРЮЛ" in found["hint"]) == bool(asked)


def test_register_extract_gives_only_codes(monkeypatch):
    page = ("Генеральный директор ИВАНОВ ИВАН\n60 Код и наименование вида деятельности 28.41 Производство\n"
            "Страница 3 из Выписка из ЕГРЮЛ 27.12.2026 02:04 ОГРН 1025900000000 52\n"
            "металлообрабатывающего оборудования\n61 ГРН и дата внесения\n"
            "63 Код и наименование вида деятельности 46.62.1 Торговля станками\n64 ГРН и дата")
    monkeypatch.setattr(registry, "PdfReader", lambda file: SimpleNamespace(
        pages=[SimpleNamespace(extract_text=lambda: page)]))
    monkeypatch.setattr(registry.time, "sleep", lambda seconds: None)
    answers = {"search-result": {"rows": [{"i": "5904038293", "t": "лист"}]}, "vyp-request": {"captchaRequired": False},
               "vyp-status": {"status": "ready"}}

    def answer(request):
        step = request.url.path.split("/")[1]
        return httpx.Response(200, json={"t": "вопрос"} if request.method == "POST" else answers[step]) \
            if step in answers or request.method == "POST" else httpx.Response(200, content=b"%PDF")
    assert registry.activities("5904038293", http(answer)) == [
        ("28.41", "Производство металлообрабатывающего оборудования"), ("46.62.1", "Торговля станками")]
    answers["vyp-request"] = {"captchaRequired": True}               # ФНС просит картинку: дальше сервис не идет
    assert registry.activities("5904038293", http(answer)) == []
