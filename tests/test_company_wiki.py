"""Сведения о компании из Википедии: сфера деятельности, сайт, статья, проверка, что компания та."""
import json

import httpx
import pytest

from backend.company import draft, registry, wiki
from backend.service import companies
from tests.test_feed_api import client  # noqa: F401 – client подключается как фикстура

ABOUT = "«Полю́с» (англ. Polus, сокр. Пл) — российская сеть супермаркетов. Крупнейший акционер — фонд. Владеет заводом."
PAGES = {1: {"index": 2, "title": "Полюс (компания)", "extract": ABOUT, "fullurl": "https://ru.wikipedia.org/wiki/1",
             "pageprops": {"wikibase_item": "Q1"}},
         2: {"index": 1, "title": "Полюс (станция)", "extract": "«Полюс» — станция метро.",
             "pageprops": {"wikibase_item": "Q2"}},
         3: {"index": 3, "title": "Магнитный момент", "extract": "Величина в физике.",
             "pageprops": {"wikibase_item": "Q3"}}}
TEXT = ("Полюс — сеть.\n== История ==\nОснована давно.\n== Деятельность ==\nПродает хлеб.\n=== Рынки ===\nРоссия.\n"
        "== Ссылки ==\nсайт")


def claim(value, rank="normal"):
    return {"rank": rank, "mainsnak": {"datavalue": {"value": value}}}


def answer(request):
    asked = request.url.params
    if asked.get("generator"):
        carded = "hastemplate" in asked["gsrsearch"]          # второй запрос: только страницы с карточкой компании
        return httpx.Response(200, json={"query": {"pages": {1: PAGES[1]} if carded else PAGES}})
    if asked.get("titles"):
        return httpx.Response(200, json={"query": {"pages": {"1": {"extract": TEXT}}}})
    if asked["props"] == "labels":
        names = {"Q9": "розничная торговля", "Q8": "хлеб", "Q7": "Хлебозавод №1", "Q6": "Победа"}
        assert set(asked["ids"].split("|")) == names.keys()      # проданной компании Q5 в запросе нет
        return httpx.Response(200, json={"entities": {key: {"labels": {"ru": {"value": name}}}
                                                      for key, name in names.items()}})
    assert asked["ids"] == "Q2|Q1|Q3"
    sold = claim({"id": "Q5"}) | {"qualifiers": {"P582": [{}]}}
    company = {"P452": [claim({"id": "Q9"})], "P1056": [claim({"id": "Q8"})],
               "P355": [claim({"id": "Q7"}), claim({"id": "Q6"}), sold],
               "P856": [claim("https://old.example"), claim("https://polus.example/en/", "preferred")]}
    names = {"labels": {"en": {"value": "Polus"}}, "aliases": {"ru": [{"value": "ПАО «Полюс»"}]}}
    return httpx.Response(200, json={"entities": {"Q2": {"claims": {"P17": []}}, "Q1": {"claims": company, **names}}})


def found(request, pages, carded=None):
    """Ответ поиска: обычный запрос находит `pages`, запрос по карточке компании – `carded`."""
    return (carded or {}) if "hastemplate" in request.url.params["gsrsearch"] else pages


@pytest.fixture(autouse=True)
def forgotten():
    """Ответы и просьбы подождать из прошлого теста не нужны."""
    for kept in (wiki._cards, wiki._answers, wiki._closed):
        kept.clear()


@pytest.fixture
def clock(monkeypatch):
    now = [100]
    monkeypatch.setattr(wiki.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(wiki.time, "sleep", lambda seconds: now.__setitem__(0, now[0] + seconds))
    return now


@pytest.fixture
def http():
    return httpx.Client(transport=httpx.MockTransport(answer))


@pytest.mark.parametrize("spheres, about, okved", [
    (["общественное питание", "розничная торговля"], "Сеть кофеен.", "56"),          # первая сфера главная
    (["пивоваренная промышленность"], "Пивоваренная компания, работает с 1990 года.", "01"),
    (["телекоммуникационная индустрия"], "Торговая марка оператора, оказывает услуги мобильной связи.", "61"),
    (["лесная промышленность"], "Холдинг, торгующийся на Московской бирже.", "13"),
    ([], "Группа компаний, работающая в сфере аграрного производства.", "01"),
    ([], "Разработчик и производитель лекарств.", "21"),
    (["грузоперевозка"], "Крупнейшая судоходная компания, один из лидеров в области морской транспортировки сжиженного "
                         "газа, сырой нефти и нефтепродуктов.", "50")])
def test_sphere_is_named_by_the_editor(spheres, about, okved):
    """«Торговая марка» не делает оператора связи торговой компанией, а «биржа» – финансовой."""
    assert wiki.sphere({"spheres": spheres, "about": about}) == okved


def test_company_is_told_from_other_articles(http):
    found = wiki.card("Полюс", http)
    assert (found["title"], found["site"], found["spheres"]) == ("Полюс (компания)", "https://polus.example/",
                                                                ["розничная торговля"])
    assert wiki.first_sentence(found["about"]) == "Российская сеть супермаркетов."
    assert wiki.sphere(found) == "47"                  # «завод» в статье есть, но торговли в ней больше
    assert wiki.card("Ромашка", http) == {}


def test_search_shows_articles_about_companies(http):
    assert wiki.companies("Полюс", http) == [{"title": "Полюс (компания)", "about": "Российская сеть супермаркетов."}]
    empty = httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(200, json={})))
    assert wiki.companies("Лотос", empty) == []


def test_title_may_say_it_is_a_company():
    """У «Победы» в Викиданных нет ни отрасли, ни формы, ни числа сотрудников."""
    pages = {i: {"index": i, "title": title, "extract": f"«Победа» — {what}.", "pageprops": {"wikibase_item": f"Q{i}"}}
             for i, (title, what) in enumerate([("Победа", "успех в бою"), ("Победа (авиакомпания)", "перевозчик")])}
    web = httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(
        200, json={"query": {"pages": found(request, pages)}} if "generator" in request.url.params else
        {"entities": {}})))
    assert wiki.companies("Победа", web) == [{"title": "Победа (авиакомпания)", "about": "Перевозчик."}]


@pytest.mark.parametrize("kind, count", [("Q6881511", 1), ("Q4830453", 1), ("Q43501", 0)])
def test_small_company_is_known_only_by_its_kind(kind, count):
    """У «Русской платины» в Викиданных сказано лишь, что это предприятие, а отрасли нет. Третий вид – зоопарк."""
    page = {"index": 1, "title": "Русская платина", "extract": "Русская платина — группа компаний.",
            "pageprops": {"wikibase_item": "Q1"}}
    web = httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(
        200, json={"query": {"pages": found(request, {1: page})}} if "generator" in request.url.params else
        {"entities": {"Q1": {"claims": {"P31": [claim({"id": kind})]}}}})))
    assert len(wiki.companies("Русская платина", web)) == count


@pytest.mark.parametrize("about, region, others", [
    ("Сеть из Перми, магазины открыты с 1990 года.", "Пермский край", []),
    ("Сеть, магазины стоят в Перми и Самаре.", "", ["Пермский край", "Самарская область"]),
    ("Сеть магазинов.", "", [])])
def test_region_comes_from_the_article(client, monkeypatch, about, region, others):  # noqa: F811
    known = {"title": "Полюс", "url": "https://ru.wikipedia.org/wiki/1", "about": f"«Полюс» — {about}", "names": [],
             "products": [], "spheres": ["розничная торговля"], "site": ""}
    monkeypatch.setattr(wiki, "card", lambda title, chosen: known)
    found = client.get("/api/draft", params={"article": "Полюс"}).json()
    assert (found["region"], sorted(found["operating_regions"])) == (region, others)
    assert ("проверьте регион" in found["hint"]) == bool(region)


@pytest.mark.parametrize("products, asked", [([], True), (["прокат машин"], False)])
def test_form_asks_for_goods_the_article_does_not_name(client, monkeypatch, products, asked):  # noqa: F811
    known = {"title": "Полюс", "url": "https://ru.wikipedia.org/wiki/1", "about": "«Полюс» — сервис проката машин.",
             "names": [], "products": products, "spheres": ["такси"], "site": ""}
    monkeypatch.setattr(wiki, "card", lambda title, chosen: known)
    monkeypatch.setattr(companies.intro, "read", lambda about: about)
    hint = client.get("/api/draft", params={"article": "Полюс"}).json()["hint"]
    assert ("впишите в «Продукцию»" in hint) == asked


def test_chosen_article_is_opened_as_it_is():
    """Поиск показывал «Везёт», а черновик отвечал, что статьи нет: в Викиданных ее объект пустой. У недавней статьи его
    нет совсем."""
    page = {"title": "Везёт (группа компаний)", "extract": "«Везёт» — сервис заказа такси.", "fullurl": "https://w/1"}

    def answer(request):
        assert request.url.params["titles"] in ("Везёт (группа компаний)", "Нет такой")
        return httpx.Response(200, json={"query": {"pages": {
            1: page if request.url.params["titles"] == page["title"] else {"title": "Нет такой", "missing": ""}}}})

    web = httpx.Client(transport=httpx.MockTransport(answer))
    found = wiki.card(page["title"], web, chosen=True)
    assert (found["about"], found["url"], found["spheres"]) == (page["extract"], "https://w/1", [])
    assert wiki.card("Нет такой", web, chosen=True) == {}


def test_company_is_found_behind_a_common_word():
    """По слову «Дымов» обычный поиск находит фамилию, завод виден только среди страниц с карточкой компании."""
    pages = {i: {"index": i, "title": title, "extract": f"«Дымов» — {what}.", "pageprops": {"wikibase_item": f"Q{i}"}}
             for i, (title, what) in enumerate([("Дымов", "фамилия"), ("Дымов (компания)", "колбасный завод")])}
    web = httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(
        200, json={"query": {"pages": found(request, {0: pages[0]}, {1: pages[1]})}}
        if "generator" in request.url.params else {"entities": {}})))
    assert wiki.companies("Дымов", web) == [{"title": "Дымов (компания)", "about": "Колбасный завод."}]


def test_dash_inside_the_name_is_not_the_end_of_it():
    about = "ПАО «Аэрофлот — Российские авиалинии» (сокр. «Аэрофлот») — российская авиакомпания. Входит в альянс."
    assert wiki.first_sentence(about) == "Российская авиакомпания."


def test_brand_is_found_while_the_registry_is_silent(client, monkeypatch):  # noqa: F811
    """ЕГРЮЛ ограничивает число запросов, а торговых марок в нем нет."""
    def limited(query):
        raise registry.RegistryError("ЕГРЮЛ временно ограничил число запросов.")
    articles = [{"title": "Билайн", "about": "Торговая марка."}, {"title": "Тестагро (компания)", "about": ""}]
    monkeypatch.setattr(registry, "search", limited)
    monkeypatch.setattr(wiki, "companies", lambda name: articles if name == "Билайн" else [])
    found = client.get("/api/registry", params={"q": "Билайн"}).json()
    assert (found["complete"], found["found"]) == (False, [])
    assert [one["company"] for one in found["articles"]] == ["", "fert"]      # вторая в сервисе уже есть
    assert client.get("/api/registry", params={"q": "Ромашка"}).status_code == 503


def test_company_is_found_while_wikipedia_is_silent(client, monkeypatch):  # noqa: F811
    def silent(name):
        raise wiki.WikiError("Википедия не ответила.")
    record = registry.Record("5904038293", 'ПАО "ПОЛЮС"', "", True, "47.11")
    monkeypatch.setattr(registry, "search", lambda query: ([record], True))
    monkeypatch.setattr(wiki, "companies", silent)
    found = client.get("/api/registry", params={"q": "Полюс"}).json()
    assert (found["complete"], found["articles"], found["found"][0]["exact"]) == (False, [], True)


@pytest.mark.parametrize("title, name", [("Группа «Самолет»", "Самолет"), ("DNS (компания)", "DNS"),
                                         ("Банк «Санкт-Петербург»", "Банк «Санкт-Петербург»")])
def test_company_is_called_as_in_the_news(title, name):
    """Заголовки пишут «Самолет», по словам «группа Самолет» эти новости не нашлись бы."""
    assert wiki.short(title) == name


def test_draft_is_built_from_an_article(client, monkeypatch):  # noqa: F811
    known = {"title": "Полюс (компания)", "url": "https://ru.wikipedia.org/wiki/1", "about": ABOUT, "names": ["Polus"],
             "products": ["хлеб"], "spheres": ["розничная торговля"], "site": "https://p.example"}
    monkeypatch.setattr(wiki, "card", lambda title, chosen: known if title == "Полюс (компания)" else {})
    found = client.get("/api/draft", params={"article": "Полюс (компания)"}).json()
    assert (found["id"], found["name"], found["inn"], found["okved"]) == ("new", "Полюс", None, "47")
    assert {source["id"] for source in found["sources"]} == {"industry", "wiki"} and found["topics"]
    ready = {key: value for key, value in found.items() if key not in ("hint", "article", "site")}
    assert client.put("/api/company/new", json=ready).json()["id"].startswith("own-")
    assert client.get("/api/draft", params={"article": "Ромашка"}).status_code == 404


def test_names_and_products_come_from_wikidata(http):
    """«ПАО Полюс» находится и так, «Победа» – обычное слово, проданная дочерняя компания не нужна."""
    found = wiki.card("Полюс", http)
    assert found["names"] == wiki.card("Полюс (компания)", http)["names"] == ["Polus", "Хлебозавод №1"]
    assert wiki.products(found) == [{"value": "хлеб", "source": "wiki", "terms": ["хлеб"]}]


@pytest.mark.parametrize("name", ["ПАО «Полюс»", "Группа Полюс"])
def test_article_is_found_by_another_name(http, name):
    assert wiki.card(name, http)["title"] == "Полюс (компания)"


def test_only_useful_sections_are_read(http):
    text = wiki.article("Полюс", http)
    assert "Продает хлеб" in text and "Россия" in text and "давно" not in text and "сайт" not in text


def test_silence_is_not_a_missing_article(clock):
    refuses = httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(429)))
    with pytest.raises(wiki.WikiError):
        wiki.card("Полюс", refuses)
    assert wiki.article("Полюс", refuses) == ""


def test_draft_is_built_without_wikipedia(client, monkeypatch):  # noqa: F811
    def silent(name):
        raise wiki.WikiError("Википедия не ответила.")
    monkeypatch.setattr(wiki, "card", silent)
    monkeypatch.setattr(registry, "record", lambda inn: registry.Record(inn, 'ПАО "ПОЛЮС"', "", True, "47.11"))
    found = client.get("/api/draft/5904038293").json()
    assert found["okved"] == "47.11" and found["hint"].startswith("Википедия не ответила")


def test_hanging_wikipedia_does_not_hold_the_form(clock):
    """Каждый запрос ждет ответа пять секунд: после третьего сервис перестает спрашивать."""
    asked = []

    def hang(request):
        asked.append(request)
        clock[0] += 5
        raise httpx.ReadTimeout("нет ответа")
    with httpx.Client(transport=httpx.MockTransport(hang)) as slow:
        with pytest.raises(wiki.WikiError):
            wiki._ask(slow, wiki.WIKI)
    assert len(asked) == 3


def test_wikipedia_is_not_asked_before_the_time_it_named(clock):
    """На третий вопрос за минуту Википедия ответила 429 и попросила подождать шесть секунд."""
    times = []

    def limited(request):
        times.append(clock[0])
        return httpx.Response(200, json={"query": {}}) if clock[0] >= 106 else \
            httpx.Response(429, headers={"retry-after": "6"})
    http = httpx.Client(transport=httpx.MockTransport(limited))
    assert wiki._ask(http, wiki.WIKI, titles="Полюс") == {"query": {}} and times == [100, 106]
    wiki._ask(http, wiki.WIKI, titles="Полюс")
    assert len(times) == 2                                            # тот же вопрос второй раз не задается
    wiki._closed[wiki.WIKI] = clock[0] + 60
    with pytest.raises(wiki.WikiError, match="подождать 60 с"):       # минуту форма не ждет
        wiki._ask(http, wiki.WIKI, titles="Магнит")
    assert len(times) == 2


def test_busy_search_is_asked_again(clock):
    """Википедия сообщает о перегрузке с кодом 200, раньше это выглядело как «статьи нет»."""
    busy = iter([httpx.Response(200, json={"error": {"code": "cirrussearch-too-busy-error"}})])
    http = httpx.Client(transport=httpx.MockTransport(lambda request: next(busy, None) or answer(request)))
    assert wiki.card("Полюс", http)["title"] == "Полюс (компания)"


@pytest.mark.parametrize("okved, used, sphere", [("68.20.21", True, "47"), ("", True, "47"), ("47.11", True, "47.11"),
                                                 ("62.01", False, "62.01")])
def test_registry_code_is_kept_when_it_tells_the_business(http, okved, used, sphere):
    """Одноименная ИТ-компания статью о торговой сети не получает."""
    record, about = draft.with_article(registry.Record("1", "АО ПОЛЮС", "", True, okved), wiki.card("Полюс", http))
    assert (record.okved, bool(about)) == (sphere, used)


@pytest.mark.parametrize("okved, kept", [("47.11", True), ("62.01", False)])
def test_article_stays_when_its_words_agree_with_the_registry(client, monkeypatch, okved, kept):  # noqa: F811
    """Сеть супермаркетов модель отнесла к продуктам питания, и описание с сайтом пропадали без объяснения."""
    known = {"title": "Полюс", "url": "https://ru.wikipedia.org/wiki/1", "about": ABOUT, "names": [], "products": [],
             "spheres": ["розничная торговля"], "site": "https://polus.example", "industry": "food_agro"}
    monkeypatch.setattr(wiki, "card", lambda name: known)
    monkeypatch.setattr(companies.intro, "read", lambda about: about)
    monkeypatch.setattr(registry, "record", lambda inn: registry.Record(inn, 'ПАО "ПОЛЮС"', "", True, okved))
    found = client.get("/api/draft/5904038293").json()
    assert (found["article"], found["okved"]) == ("Полюс" if kept else "", okved)
    assert ("другой сферы" in found["hint"]) != kept


def test_holding_gets_its_business_and_a_hint(client, monkeypatch):  # noqa: F811
    known = {"title": "Полюс (компания)", "url": "https://ru.wikipedia.org/wiki/1", "about": ABOUT,
             "names": ["Polus"], "products": ["хлеб"], "spheres": ["розничная торговля"], "site": "https://p.example"}
    monkeypatch.setattr(wiki, "card", lambda name: known)
    monkeypatch.setattr(registry, "record", lambda inn: registry.Record(inn, 'ПАО "ПОЛЮС"', "", True, "68.20"))
    found = client.get("/api/draft/5904038293").json()
    assert found["okved"] == "47" and found["description"] == "Российская сеть супермаркетов."
    assert "68.20" in found["hint"] and "сфера «Розничная торговля»" in found["hint"]
    assert found["site"] == "https://p.example"
    assert "wiki" in {source["id"] for source in found["sources"]} and "Polus" in found["aliases"]
    assert found["products"][0] == {"value": "хлеб", "source": "wiki", "terms": ["хлеб"]}


def test_factory_does_not_buy_what_it_makes(client, monkeypatch):  # noqa: F811
    known = {"title": "Полюс", "url": "https://ru.wikipedia.org/wiki/1", "about": "«Полюс» — кирпичный завод.",
             "names": [], "products": ["кирпич"], "spheres": [], "site": "", "industry": "construction_realty"}
    monkeypatch.setattr(wiki, "card", lambda name: known)
    monkeypatch.setattr(registry, "record", lambda inn: registry.Record(inn, 'АО "ПОЛЮС"', "", True, "23.32"))
    found = client.get("/api/draft/5904038293").json()
    phrases = [term for group in companies.FACT_GROUPS for fact in found.get(group, []) for term in fact["terms"]]
    assert found["products"][0]["value"] == "кирпич" and "цемент" in phrases
    assert len(phrases) == len(set(phrases)) and all(fact["value"] != "кирпич" for fact in found["inputs"])


def test_holding_without_known_business_gets_no_guesses(client, monkeypatch):  # noqa: F811
    """Код 64.20 – холдинг. По нему компании, которая выращивает лосося, доставались конкуренты и сырье банка."""
    monkeypatch.setattr(wiki, "card", lambda name: {})
    monkeypatch.setattr(registry, "record", lambda inn: registry.Record(inn, 'ПАО "ИНАРКТИКА"', "", True, "64.20",
                                                                        "Деятельность холдинговых компаний"))
    found = client.get("/api/draft/7816430057").json()
    assert found["okved"] == found["description"] == "" and "Выберите сферу сами" in found["hint"]
    assert not any(found[group] for group in ("topics", "products", "inputs", "customers", "suppliers", "competitors"))


def test_facts_come_from_article_when_site_is_closed(client, monkeypatch):  # noqa: F811
    class Model:
        def chat(self, messages):
            return json.dumps({"products": [{"value": "хлеб", "terms": [], "quote": "Продает хлеб"}]})

    def refuse(url):
        raise draft.SiteError("Сайт не открылся.")
    monkeypatch.setattr(draft, "site_text", refuse)
    monkeypatch.setattr(wiki, "article", lambda title: "Продает хлеб")
    monkeypatch.setattr(companies, "make_client", lambda **settings: Model())
    question = {"name": "Полюс", "site": "p.example", "article": "Полюс (компания)"}
    found = client.post("/api/site", json=question).json()
    assert found["facts"]["products"] == [{"value": "хлеб", "source": "wiki", "terms": ["хлеб"]}]
    assert found["sources"] == [] and found["problem"] == "Сайт не открылся."
    assert client.post("/api/site", json=question | {"article": ""}).status_code == 502
