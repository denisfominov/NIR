from backend.news.clean import clean_all, clean_text


def item(title, summary="", body=""):
    return {"id": title or "x", "title": title, "summary": summary, "body": body}


def test_clean_text():
    raw = ('<p>Rate &amp; outlook: see <a href="https://x">the bill</a>.</p><p>Second&nbsp;&nbsp;line</p>'
           '<script>var a=1;</script>')
    assert clean_text(raw) == "Rate & outlook: see the bill.\nSecond line"
    assert clean_text("&amp;quot;Q&amp;quot;") == '"Q"'
    assert clean_text('Новость &lt;source srcset="https://x/a.jpeg 800w, https://x/b...') == "Новость"
    assert clean_text("Спрос &lt; предложения, 5 &lt; 7") == "Спрос < предложения, 5 < 7"
    assert clean_text(None) == ""


def test_name_of_the_source_is_cut_from_the_title():
    [news] = clean_all([{**item("Сеть открыла магазин | New Retail"), "source": "New Retail"}])
    assert news["title"] == "Сеть открыла магазин"
    assert clean_all([item("Рынок | обзор")])[0]["title"] == "Рынок | обзор"


def test_clean_all():
    items = clean_all([
        item("  Rate <b>kept</b> ", "<p>Rate kept</p>"),
        item("Fuel prices", "Prices rose", "<div>Prices rose</div>"),
        item("<br>", "orphan text"),
    ])
    assert [i["title"] for i in items] == ["Rate kept", "Fuel prices"]
    assert items[0]["summary"] == "" and items[0]["has_text"] is False
    assert items[1]["body"] == "" and items[1]["has_text"] is True


def test_unseen_signs_do_not_break_words():
    assert clean_text("Санкт\u2011Петербург, до\u00adрога, бо\u0301льший, 5\u202fтысяч") == \
        "Санкт-Петербург, дорога, больший, 5 тысяч"
