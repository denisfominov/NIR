from datetime import datetime, timezone

import httpx

from backend.news import fulltext
from backend.news.store import connect, regroup, save_items
from backend.news.window import load_window

PAGE = """<html><head><title>x</title></head><body><nav>Главная | Рубрики | Войти</nav>
<article><h1>Северсталь подняла цены</h1>
<p>Компания повысила цены на горячекатаный прокат на 5% с января. Решение связано с ростом цен на руду и уголь,
сообщили в пресс-службе металлургического комбината.</p>
<p>Аналитики ожидают, что за Северсталью последуют другие производители стали.</p></article>
<footer>Все права защищены</footer></body></html>"""


def raw(id, source, title, url=None, body=""):
    t = "2026-12-18T12:00:00+00:00"
    return {"id": id, "source_id": source, "source": source.upper(), "country": "RU", "official": False,
            "url": url if url is not None else f"https://example.org/{id}", "title": title, "summary": "",
            "body": body, "has_text": bool(body), "published_at": t, "fetched_at": t}


def fake_http(pages):
    def handler(request):
        page = pages.get(request.url.path.strip("/"))
        return httpx.Response(200, html=page) if page else httpx.Response(403)
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_extract_drops_menu_and_title():
    text = fulltext.extract(PAGE, "Северсталь подняла цены")
    # результат не зависит от уже обработанных страниц: тот же текст на пятой странице не пропадает
    assert all(fulltext.extract(PAGE, "Северсталь подняла цены") == text for _ in range(5))
    assert text.startswith("Компания повысила цены")
    assert "Аналитики" in text and "Войти" not in text and "права защищены" not in text


def test_text_of_the_article_itself_in_its_own_encoding():
    other = "Совсем о другом событии на рынке. " * 30
    teasers = "".join(f"<div><h2>Другая новость {i}</h2><p>{other}</p></div>" for i in range(9))
    page = PAGE.replace("<footer>", f'<div class="region region-bottom-content">{teasers}</div><footer>')
    assert "другом событии" not in fulltext.extract(page) and "Аналитики" in fulltext.extract(page)
    closed = PAGE.replace("<p>Компания", "<p>Станьте нашим подписчиком, чтобы получить доступ. Компания")
    assert fulltext.extract(closed, "Северсталь подняла цены") == ""
    # сервер не назвал кодировку, она указана в странице
    old = PAGE.replace("<head>", '<head><meta charset="windows-1251">').encode("windows-1251")
    answer = httpx.Response(200, content=old, headers={"content-type": "text/html"})
    with httpx.Client(transport=httpx.MockTransport(lambda request: answer),
                      default_encoding=fulltext.client()._default_encoding) as http:
        assert "Северсталь" in fulltext.download(http, "https://example.org/a")[1]


def test_fetches_only_needed_pages_once(tmp_path):
    conn = connect(tmp_path / "news.db")
    save_items(conn, [raw("a", "kommersant", "Северсталь подняла цены"), raw("b", "vedomosti", "Закрытая страница"),
                      raw("c", "tass", "ТАСС"), raw("d", "bbc", "English"),
                      raw("e", "kursiv", "С текстом", body="Есть"), raw("f", "rbc", "Без ссылки", url="")])
    http = fake_http({"a": PAGE})
    assert fulltext.fetch_bodies(conn, http, pause=0) == {"with_text": 1, "without_text": 1}
    statuses = dict(conn.execute("SELECT item_id, status FROM bodies").fetchall())
    assert statuses == {"a": 200, "b": 403}
    assert fulltext.pending(conn) == []
    # без сети страница скачивается еще раз через час, а закрытая (403) – нет
    with conn:
        conn.execute("UPDATE bodies SET status = 0, text = '' WHERE item_id = 'a'")
    assert fulltext.pending(conn) == []
    with conn:
        conn.execute("UPDATE bodies SET fetched_at = '2026-12-18T12:00:00+00:00'")
    assert [item["id"] for item in fulltext.pending(conn)] == ["a"]
    assert fulltext.fetch_bodies(conn, fake_http({}), pause=0) == {"with_text": 0, "without_text": 1}
    assert fulltext.pending(conn) == []


def test_late_news_gets_its_text_too(tmp_path):
    conn = connect(tmp_path / "news.db")
    late = raw("a", "agbz", "Мораторий") | {"published_at": "2026-12-14T12:00:00+00:00"}
    save_items(conn, [late])
    assert [item["id"] for item in fulltext.pending(conn, "2026-12-18T00:00:00+00:00")] == ["a"]
    assert fulltext.pending(conn, "2026-12-19T00:00:00+00:00") == []


def test_line_under_many_articles_of_one_publisher_is_not_part_of_the_news(tmp_path):
    conn, teaser = connect(tmp_path / "news.db"), "Роль учетных систем в работе российских магазинов"
    save_items(conn, [raw(str(n), "kommersant", f"Новость {n}") for n in range(7)] + [raw("x", "vedomosti", "Другая")])
    with conn:
        conn.executemany("INSERT INTO bodies VALUES (?, 200, ?, '2026-12-18T12:00:00+00:00')",
                         [(str(n), f"Текст {n}\n{teaser}\nАвторы") for n in range(5)])
    lines = fulltext.repeated(conn, "kommersant")
    assert lines == {teaser} and fulltext.repeated(conn, "vedomosti") == set()     # короткие строки остаются
    with conn:                                                  # в сохраненных текстах строки уже нет, но она известна
        conn.execute("UPDATE bodies SET text = 'Чистый текст'")
    assert fulltext.repeated(conn, "kommersant") == {teaser}
    assert fulltext.without(f"Свой текст\n{teaser}", lines) == "Свой текст"
    assert fulltext.without(teaser, lines) == teaser


def test_address_of_the_publisher_is_not_part_of_the_news(tmp_path):
    """Под видео у «Известий» стоят время и адрес редакции: по нему новости находились компаниям из Москвы."""
    page = PAGE.replace("<p>Компания", "<p>2026-12-27T12:41:19+03:00</p><p>115093</p><p>info@example.org</p>"
                                       "<p>Москва, Россия</p><p>Компания")
    text = fulltext.extract(page, "Северсталь подняла цены")
    assert text.startswith("Москва, Россия\nКомпания") and "115093" not in text and "info" not in text
    conn = connect(tmp_path / "news.db")
    save_items(conn, [raw(str(n), "izvestia", f"Новость {n}") for n in range(10)] + [raw("a", "izvestia", "Видео")])
    with conn:
        conn.executemany("INSERT INTO bodies VALUES (?, 200, ?, '2026-12-18T12:00:00+00:00')",
                         [(str(n), f"Москва, Россия\nТекст {n}") for n in range(10)])
    video = "<html><body><article><p>Москва, Россия</p><p>Видео</p></article></body></html>"
    assert fulltext.fetch_bodies(conn, fake_http({"a": video}), pause=0) == {"with_text": 0, "without_text": 1}


def test_lines_about_other_articles_are_dropped():
    """«Подробнее – в материале «Почтенный железнодорожник»» находился по слову из чужого заголовка."""
    aside = ("Подробнее — в материале «Ъ» «Почтенный железнодорожник».", "Читайте РБК в Telegram.",
             "Источник: mcx.gov.ru", "Подпишитесь на нас в Dzen", "Фото: Северсталь")
    page = PAGE.replace("</article>", "".join(f"<p>{line}</p>" for line in aside) +
                        "<p>Читайте условия договора: цена на прокат меняется раз в квартал.</p></article>")
    text = fulltext.extract(page, "Северсталь подняла цены")
    assert not any(line in text for line in aside) and "раз в квартал" in text


def test_article_of_prime_starts_with_the_city():
    head = ("<p>Компания повысила цены... | 26.12.2026, ПРАЙМ</p><p>газпром</p><p>металлургия</p>"
            "<p>МОСКВА, 26 дек - ПРАЙМ. ")
    text = fulltext.extract(PAGE.replace("<p>Компания", head + "Компания"), "Северсталь подняла цены")
    assert text.startswith("МОСКВА, 26 дек - ПРАЙМ. Компания повысила цены") and "газпром" not in text


def test_server_error_is_not_an_article(tmp_path):
    """22 декабря ПРАЙМ с кодом 200 отдал десять страниц с ошибкой PHP."""
    conn = connect(tmp_path / "news.db")
    save_items(conn, [raw("a", "prime", "Северсталь подняла цены")])
    broken = "<html><body><p>Warning: require_once(log4php/Logger.php): failed to open stream: No such file or " \
             "directory in /www/lib/log.php on line 3</p></body></html>"
    fulltext.fetch_bodies(conn, fake_http({"a": broken}), pause=0)
    with conn:
        conn.execute("UPDATE bodies SET fetched_at = '2026-12-18T12:00:00+00:00'")
    assert fulltext.fetch_bodies(conn, fake_http({"a": PAGE}), pause=0) == {"with_text": 1, "without_text": 0}


def test_broken_link_or_page_does_not_stop_the_others(tmp_path, monkeypatch):
    """Иначе новость с такой ссылкой оставалась бы в очереди, и все следующие сборы падали бы на ней без текстов."""
    conn = connect(tmp_path / "news.db")
    links = {"b": "https://site.ru:порт/b", "c": "//kursiv.media/c", "d": "https://пример..рф/d"}
    save_items(conn, [raw("a", "rbc", "Северсталь подняла цены"), raw("e", "prime", "Страница с ошибкой")] +
               [raw(i, "kursiv", f"Новость {i}", url=url) for i, url in links.items()])
    extract = fulltext.extract
    monkeypatch.setattr(fulltext, "extract", lambda html, title: 1 / 0 if "ошибкой" in title else extract(html, title))
    found = fulltext.fetch_bodies(conn, fake_http({"a": PAGE, "e": PAGE}), pause=0)
    assert found == {"with_text": 1, "without_text": 4}
    answers = conn.execute("SELECT item_id, status FROM bodies ORDER BY item_id").fetchall()
    assert [tuple(row) for row in answers] == [("a", 200), ("b", 0), ("c", 0), ("d", 0), ("e", 500)]


def test_publisher_that_asks_for_pauses_gives_one_page_per_collection(tmp_path):
    conn = connect(tmp_path / "news.db")
    save_items(conn, [raw(i, "stroygaz", f"Новость {i}", url=f"https://stroygaz.ru/{i}") for i in "ab"] +
               [raw(i, "rbc", f"Галерея {i}", url=f"https://www.rbc.ru/photoslider/{i}") for i in "cd"])
    assert len(fulltext.pending(conn)) == 2                # фотогалереи robots.txt закрывает
    for left in (1, 0):
        fulltext.fetch_bodies(conn, fake_http({}), pause=0)
        assert len(fulltext.pending(conn)) == left


def test_page_written_by_another_process_is_not_an_error(tmp_path, monkeypatch):
    conn = connect(tmp_path / "news.db")
    save_items(conn, [raw("a", "kommersant", "Северсталь подняла цены"), raw("b", "vedomosti", "Закрытая")])
    items = fulltext.pending(conn)
    # другой процесс успел записать обе страницы, пока этот их скачивал: «a» без текста, «b» с текстом
    with conn:
        conn.execute("INSERT INTO bodies VALUES ('a', 0, '', 't'), ('b', 200, 'Свой текст', 't')")
    monkeypatch.setattr(fulltext, "pending", lambda conn, since="": items)
    assert fulltext.fetch_bodies(conn, fake_http({"a": PAGE}), pause=0) == {"with_text": 1, "without_text": 1}
    texts = dict(conn.execute("SELECT item_id, text FROM bodies").fetchall())
    assert texts["a"].startswith("Компания повысила") and texts["b"] == "Свой текст"


def test_slice_gets_lead_from_own_page_or_group(tmp_path):
    conn = connect(tmp_path / "news.db")
    # одна новость в двух лентах: главная запись – ТАСС без страницы, текст есть у Коммерсанта
    save_items(conn, [raw("t", "tass", "Северсталь подняла цены на прокат"),
                      raw("k", "kommersant", "Северсталь подняла цены на прокат")])
    regroup(conn)
    fulltext.fetch_bodies(conn, fake_http({"k": PAGE}), pause=0)
    items = load_window(conn, datetime(2026, 12, 18, tzinfo=timezone.utc), datetime(2026, 12, 19, tzinfo=timezone.utc))
    assert len(items) == 1
    assert items[0]["body"].startswith("Компания повысила цены")
    assert len(items[0]["body"]) <= fulltext.LEAD_CHARS
