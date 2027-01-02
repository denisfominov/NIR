"""Скачивание RSS-лент из списка `backend/news/sources.py`. Берутся все записи ленты: некоторые издания отдают их за
сутки и больше, и после перерыва в сборе новости не теряются. Id новости – хэш ссылки, поэтому запись, пришедшая в
двух сборах или в двух базах, не дублируется.

    uv run python -m backend.news.fetch                 # проверить, какие ленты отвечают
"""

import hashlib
import re
from calendar import timegm
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from urllib.parse import urlsplit

import feedparser
import httpx

from backend.news.sources import SOURCES

TIMEOUT_SECONDS = 8
RETRIES = 1
# видео, эфиры и фотогалереи: текста в них нет, и среди 25 таких новостей с оценкой ни одной важной
NO_TEXT = re.compile(r"iz\.ru/(\d+/)?video/|rbc\.ru/(tv|radio|photoslider|photoreport)/|/gallery/")
USER_AGENT = "NewsRanking/0.1 (+research prototype)"


def download(url):
    error = None
    for _ in range(RETRIES + 1):
        try:
            resp = httpx.get(url, timeout=TIMEOUT_SECONDS, follow_redirects=True, headers={"User-Agent": USER_AGENT})
        except httpx.TransportError as e:
            error = f"network: {e.__class__.__name__}"
            continue
        if resp.status_code == 200:
            return resp.content
        error = f"HTTP {resp.status_code}"
        if resp.status_code < 500:
            break
    raise RuntimeError(error)


def _published(entry):
    for key in ("published_parsed", "updated_parsed"):
        if entry.get(key):
            return datetime.fromtimestamp(timegm(entry[key]), tz=timezone.utc).isoformat(timespec="seconds")
    return None


def _link(entry) -> str:
    """Ссылка на новость или пустая строка, если открыть ее нельзя: «Ведомости» дали https://www."""
    # у РБК после своей ссылки идут ссылки «по теме», и feedparser берет последнюю из них. Верная стоит и в pdalink
    url = entry.get("pdalink") or entry.get("link") or ""
    try:
        parts = urlsplit(url)
    except ValueError:
        return ""
    return url if parts.scheme in ("http", "https") and parts.netloc and (parts.path.strip("/") or parts.query) else ""


def parse_feed(source, content, fetched_at):
    feed = feedparser.parse(content)
    if not feed.entries:                                  # лента всегда хранит последние записи, пустой она не бывает
        raise RuntimeError("not a valid RSS feed" if feed.bozo else "empty feed")
    items = []
    for entry in feed.entries:
        url = _link(entry)
        if NO_TEXT.search(url):
            continue
        title = entry.get("title", "")
        # у РБК статья лежит в своем поле, а в общем для лент `content` – подпись к фотографии
        body = entry.get("rbc_news_full-text") or (entry["content"][0].get("value", "") if entry.get("content") else "")
        items.append({
            "id": hashlib.sha1((url or title).encode("utf-8")).hexdigest()[:16],
            "source_id": source["id"],
            "source": source["name"],
            "country": source.get("country", "RU"),
            "official": bool(source.get("official")),
            "url": url,
            "title": title,
            "summary": entry.get("summary", ""),
            "body": body,
            "published_at": _published(entry),
            "fetched_at": fetched_at,
        })
    return items


def fetch_source(source, get=download):
    fetched_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    try:
        items = parse_feed(source, get(source["url"]), fetched_at)
    except Exception as e:
        return [], {"source": source["id"], "ok": False, "items": 0, "error": str(e)}
    return items, {"source": source["id"], "ok": True, "items": len(items), "error": None}


def fetch_all(sources=None, get=download):
    sources = SOURCES if sources is None else sources
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda s: fetch_source(s, get), sources))
    items = [item for found, _ in results for item in found]
    return items, [status for _, status in results]


if __name__ == "__main__":
    for status in fetch_all()[1]:
        print(f"{status['source']:<12} {status['items']:>3}  {status['error'] or ''}")
