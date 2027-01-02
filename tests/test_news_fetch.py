import pytest

from backend.news import fetch
from backend.news.fetch import fetch_all, fetch_source
from backend.news.sources import CLOSED, SOURCES, TITLES

RSS = b"""<?xml version="1.0" encoding="UTF-8"?><rss version="2.0"><channel><title>T</title>
<item><title>Rate kept at 14%</title><link>https://example.com/a</link>
<description>&lt;p&gt;Board decision&lt;/p&gt;</description>
<pubDate>Fri, 11 Sep 2026 13:30:00 +0300</pubDate></item>
<item><title>No date</title><link>https://example.com/b</link></item>
<item><title>Third</title><link>https://example.com/c</link></item>
</channel></rss>"""

SOURCE = {"id": "x", "name": "Example", "url": "https://example.com/rss", "country": "KZ"}


def test_parse_items():
    items, status = fetch_source(SOURCE, get=lambda url: RSS)
    assert status == {"source": "x", "ok": True, "items": 3, "error": None}
    a, b, _ = items
    assert (a["title"], a["url"]) == ("Rate kept at 14%", "https://example.com/a")
    assert (a["country"], a["source"]) == ("KZ", "Example")
    assert a["published_at"] == "2026-09-11T10:30:00+00:00"
    assert a["summary"] == "<p>Board decision</p>"
    assert b["published_at"] is None and b["fetched_at"]
    assert a["id"] != b["id"]


@pytest.mark.parametrize("link", ["http://[broken/a", "//site.ru/a", "javascript:void(0)", "https://www."])
def test_news_with_a_broken_link_stays_without_it(link):
    rss = f"<rss version='2.0'><channel><item><title>Плохая</title><link>{link}</link></item>" \
          "<item><title>Хорошая</title><link>https://site.ru/b</link></item></channel></rss>"
    found = fetch.parse_feed({"id": "rbc", "name": "РБК"}, rss.encode(), "2026-12-18T10:00:00+00:00")
    assert [(item["title"], item["url"]) for item in found] == [("Плохая", ""), ("Хорошая", "https://site.ru/b")]


def test_rbc_link_is_its_own_and_not_a_related_one():
    feed = b"""<rss version="2.0" xmlns:rbc_news="https://www.rbc.ru"><channel><title>R</title><item><title>New</title>
<link>https://www.rbc.ru/finances/new</link><pdalink>https://www.rbc.ru/finances/new</pdalink><rbc_news:related_links>
<link url="https://www.rbc.ru/economics/old"><rbc_news:title>Old</rbc_news:title></link></rbc_news:related_links>
</item></channel></rss>"""
    assert [item["url"] for item in fetch_source(SOURCE, get=lambda url: feed)[0]] == ["https://www.rbc.ru/finances/new"]


def test_rbc_article_comes_from_its_own_field_and_not_from_a_photo_caption():
    feed = """<rss version="2.0" xmlns:rbc_news="https://www.rbc.ru"
xmlns:content="http://purl.org/rss/1.0/modules/content/"><channel><title>R</title><item><title>New</title>
<content:encoded>Photo caption</content:encoded><rbc_news:full-text>Whole article</rbc_news:full-text></item>
<item><title>Other</title><content:encoded>Text of another feed</content:encoded></item></channel></rss>"""
    items, _ = fetch_source(SOURCE, get=lambda url: feed.encode())
    assert [item["body"] for item in items] == ["Whole article", "Text of another feed"]


def test_feed_without_entries_is_a_failure():
    status = fetch_source(SOURCE, get=lambda url: b'<rss version="2.0"><channel><title>X</title></channel></rss>')[1]
    assert not status["ok"] and status["error"] == "empty feed"


def test_failed_source_does_not_stop_others():
    def get(url):
        if "bad" in url:
            raise RuntimeError("HTTP 404")
        return RSS
    items, statuses = fetch_all([SOURCE, {**SOURCE, "id": "bad", "url": "https://bad.example.com"}], get=get)
    assert len(items) == 3
    assert statuses[1] == {"source": "bad", "ok": False, "items": 0, "error": "HTTP 404"}


class Response:
    def __init__(self, status_code, content=b""):
        self.status_code = status_code
        self.content = content


def fake_get(monkeypatch, *responses):
    calls = []

    def get(url, **kwargs):
        calls.append(kwargs["headers"]["User-Agent"])
        answer = responses[len(calls) - 1]
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(fetch.httpx, "get", get)
    return calls


def test_download_retries_server_error(monkeypatch):
    calls = fake_get(monkeypatch, Response(503), Response(200, RSS))
    assert fetch.download("https://example.com/rss") == RSS
    assert calls == [fetch.USER_AGENT] * 2


def test_download_does_not_retry_client_error(monkeypatch):
    calls = fake_get(monkeypatch, Response(404))
    with pytest.raises(RuntimeError, match="HTTP 404"):
        fetch.download("https://example.com/rss")
    assert len(calls) == 1


def test_download_reports_network_error(monkeypatch):
    error = fetch.httpx.ConnectError("refused")
    fake_get(monkeypatch, error, error)
    with pytest.raises(RuntimeError, match="network: ConnectError"):
        fetch.download("https://example.com/rss")


def test_sources_have_unique_ids_and_https_urls():
    ids = [s["id"] for s in SOURCES]
    assert len(ids) == len(set(ids))
    assert all(s["url"].startswith("https://") for s in SOURCES)


def test_closed_feeds_are_not_collected_but_keep_their_titles():
    assert not CLOSED & {s["id"] for s in SOURCES} and CLOSED <= TITLES.keys()


def test_videos_and_galleries_are_not_collected():
    item = "<item><title>Новость {0}</title><link>https://iz.ru/{0}</link></item>"
    feed = "<rss version='2.0'><channel><title>X</title>" + "".join(
        map(item.format, ("2054321/video/pozhar", "2054322/2026-12-28/pozhar", "video/pozhar"))) + "</channel></rss>"
    items, status = fetch_source(SOURCE, get=lambda url: feed.encode())
    assert [one["url"] for one in items] == ["https://iz.ru/2054322/2026-12-28/pozhar"]
