"""Склейка повторов: записи об одном событии из разных лент становятся одной новостью.

Повтор – та же ссылка без меток `utm_` или похожий заголовок с началом анонса: косинусная близость TF-IDF по буквенным
n-граммам не ниже `THRESHOLD`, время публикации отличается не больше чем на `WINDOW`. Главная запись группы – с самым
длинным текстом.
"""

import re
from datetime import datetime, timedelta
from urllib.parse import parse_qsl, urlencode, urlsplit

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.utils.extmath import safe_sparse_dot

THRESHOLD = 0.40
WINDOW = timedelta(hours=72)
BLOCK = 500                # строк матрицы близости за раз: целиком на неделю новостей она заняла бы больше гигабайта
NON_WORD = re.compile(r"[^\w ]+")


def _normalize(text):
    return NON_WORD.sub(" ", text.lower().replace("\u0451", "\u0435"))


def _url_key(url):
    if not url:
        return None
    parts = urlsplit(url.strip())
    query = urlencode(sorted((k, v) for k, v in parse_qsl(parts.query) if not k.lower().startswith("utm_")))
    return f"{parts.netloc.lower().removeprefix('www.')}{parts.path.rstrip('/')}?{query}"


def _time(item):
    value = item.get("published_at") or item.get("fetched_at")
    return datetime.fromisoformat(value) if value else None


def _close_in_time(a, b):
    ta, tb = _time(a), _time(b)
    return ta is None or tb is None or abs(ta - tb) <= WINDOW


def _earliest(item):
    t = _time(item)
    return t.timestamp() if t else float("inf")


def _main(members):
    return max(members, key=lambda i: (i["has_text"], len(i["summary"]) + len(i["body"]), -_earliest(i)))


def vectors(items):
    """TF-IDF заголовка и начала анонса, строка на новость. Время линейно по объему текста."""
    texts = [_normalize(f"{i['title']} {i['summary'][:200]}") for i in items]
    return TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True).fit_transform(texts)


def similar_pairs(items, matrix, threshold):
    """{(a, b): близость} для пар новостей a < b, похожих по тексту и вышедших не дальше `WINDOW` друг от друга.
    Новости перебираются по времени, и каждая сравнивается только с вышедшими за `WINDOW` после нее. В памяти
    одновременно лежит `BLOCK` столбцов матрицы близости."""
    times = [_time(item) for item in items]
    order = sorted(range(len(items)), key=lambda i: (times[i] is not None, times[i], i) if times[i] else (False, 0, i))
    stamps = np.array([times[i].timestamp() if times[i] else -np.inf for i in order])
    rows, pairs = matrix[order], {}            # строки единичной длины, поэтому косинус – скалярное произведение
    for start in range(0, len(items), BLOCK):
        block = rows[start:start + BLOCK]
        last = stamps[start + block.shape[0] - 1]                    # новость без времени сравнивается со всеми
        end = np.searchsorted(stamps, last + WINDOW.total_seconds(), "right") if stamps[start] > -np.inf else len(items)
        similarity = safe_sparse_dot(rows[start:end], block.T.tocsr(), dense_output=True)
        for later, first in np.argwhere(similarity >= threshold):
            if later > first:
                a, b = sorted((order[start + int(first)], order[start + int(later)]))
                if _close_in_time(items[a], items[b]):
                    pairs[a, b] = similarity[later, first]
    return pairs


def group_duplicates(items, threshold=THRESHOLD):
    parent = list(range(len(items)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def join(a, b):
        parent[find(a)] = find(b)

    by_url = {}
    for i, item in enumerate(items):
        key = _url_key(item["url"])
        if key in by_url:
            join(i, by_url[key])
        elif key:
            by_url[key] = i

    if len(items) > 1:
        # Склейка по полной связи: две группы объединяются, только если каждая запись одной похожа на каждую запись
        # другой и в них нет записей из одной ленты. При склейке по одной похожей паре шаблонные заметки
        # («Чистая прибыль X по РСБУ за 9 месяцев») сцеплялись в группы по 100 записей разных новостей, а в срез
        # из группы идет одна запись. Пары перебираются от самых похожих.
        similar = similar_pairs(items, vectors(items), threshold)
        members = {}
        for i in range(len(items)):
            members.setdefault(find(i), []).append(i)
        for a, b in sorted(similar, key=lambda pair: (-similar[pair], pair)):
            ra, rb = find(a), find(b)
            if ra == rb:
                continue
            first, second = members[ra], members[rb]
            if {items[i]["source_id"] for i in first} & {items[i]["source_id"] for i in second}:
                continue
            if all((min(x, y), max(x, y)) in similar for x in first for y in second):
                join(ra, rb)
                members[rb] = second + members.pop(ra)

    clusters = {}
    for i in range(len(items)):
        clusters.setdefault(find(i), []).append(items[i])

    groups = []
    for members in clusters.values():
        main = _main(members)
        first = min(members, key=lambda m: (_earliest(m), m["id"]))
        times = [t for t in map(_time, members) if t]
        groups.append({
            "id": first["id"],
            "main": main,
            "items": [m["id"] for m in members],
            "sources": sorted({m["source"] for m in members}),
            "first_seen": min(times).isoformat() if times else None,
        })
    groups.sort(key=lambda g: (-len(g["sources"]), g["first_seen"] or ""))
    return groups
