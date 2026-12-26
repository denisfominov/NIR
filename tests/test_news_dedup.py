from backend.news import dedup
from backend.news.dedup import group_duplicates


def item(id, source, title, url=None, published="2026-10-22T10:00:00+00:00", summary=""):
    return {"id": id, "source_id": source, "source": source.upper(), "title": title, "summary": summary, "body": "",
            "has_text": bool(summary), "url": url or f"https://{source}.example/{id}", "published_at": published,
            "fetched_at": published}


def groups_of(items):
    return sorted(sorted(g["items"]) for g in group_duplicates(items))


def test_same_event_from_different_sources_is_merged():
    items = [
        item("a", "tass", "Earthquake of magnitude 7.0 hit Tibet"),
        item("b", "rbc", "Magnitude 7.0 earthquake hit Tibet", summary="Details of the quake"),
        item("c", "tass", "Central bank kept the key rate at 14 percent"),
    ]
    groups = group_duplicates(items)
    assert groups_of(items) == [["a", "b"], ["c"]]
    merged = next(g for g in groups if len(g["items"]) == 2)
    assert merged["id"] == "a" and merged["main"]["id"] == "b" and merged["sources"] == ["RBC", "TASS"]


def test_similar_titles_in_one_source_stay_apart():
    items = [item("a", "cbr", "Inflation expectations rose in September"),
             item("b", "cbr", "Inflation expectations fell in September")]
    assert groups_of(items) == [["a"], ["b"]]


def test_template_news_do_not_chain_into_one_group():
    # каждая соседняя пара похожа, но это разные новости: группа «по цепочке» съела бы их все
    items = [item("a", "finam", "Чистая прибыль Промомеда по РСБУ за 9 месяцев выросла в 30 раз"),
             item("b", "prime", "Чистая прибыль Газпрома по РСБУ за 9 месяцев выросла в 3 раза"),
             item("c", "finam", "Чистая прибыль Газпрома по РСБУ за 9 месяцев составила 114,8 млрд рублей"),
             item("d", "vedomosti", "Чистая прибыль Газпрома за 9 месяцев составила 114,8 млрд рублей"),
             item("e", "interfax", "Чистая прибыль Аэрофлота по РСБУ за 9 месяцев упала на 68,7%")]
    found = groups_of(items)
    assert ["c", "d"] in found and all(len(group) <= 3 for group in found)
    assert not any({"a", "c"} <= set(group) or {"a", "e"} <= set(group) for group in found)


def test_far_apart_in_time_stay_apart():
    items = [item("a", "tass", "Earthquake of magnitude 7.0 hit Tibet"),
             item("b", "rbc", "Earthquake of magnitude 7.0 hit Tibet", published="2026-10-28T10:00:00+00:00")]
    assert groups_of(items) == [["a"], ["b"]]


def test_urls():
    items = [
        item("a", "tass", "One", url="https://www.news.example/x/?utm_source=rss"),
        item("b", "tass", "Two", url="https://news.example/x"),
        item("c", "banki", "Three", url="https://banki.example/news/?id=1"),
        item("d", "banki", "Four", url="https://banki.example/news/?id=2"),
    ]
    assert groups_of(items) == [["a", "b"], ["c"], ["d"]]


def test_every_close_pair_is_found_in_any_block(monkeypatch):
    # 40 записей об одном событии раз в 6 часов: пара есть у каждых двух, между которыми не больше 72 часов
    items = [item(f"n{i}", f"s{i}", "Earthquake hit Tibet",
                  published=f"2026-10-{1 + i // 4:02}T{i % 4 * 6:02}:00:00+00:00") for i in range(40)][::-1]
    every = {(a, b) for a in range(40) for b in range(a + 1, 40) if b - a <= 12}
    for block in (1, 7, 500):
        monkeypatch.setattr(dedup, "BLOCK", block)
        assert set(dedup.similar_pairs(items, dedup.vectors(items), 0.4)) == every
    items[3] = {**items[3], "published_at": None, "fetched_at": None}         # без времени – пара с любой записью
    assert set(dedup.similar_pairs(items, dedup.vectors(items), 0.4)) >= {(3, b) for b in range(4, 40)}
