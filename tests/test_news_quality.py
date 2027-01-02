"""Замечания к собранным новостям: язык, текст, одинаковое начало статей."""
from datetime import datetime, timedelta, timezone

from backend.news import quality
from backend.news.store import connect, save_items
from tests.test_news_fulltext import raw

NOW = datetime(2026, 12, 18, 18, tzinfo=timezone.utc)


def base(tmp_path, source, title, texts, count=12):
    conn = connect(tmp_path / f"{source}.db")
    save_items(conn, [raw(str(n), source, f"{title} {n}") for n in range(count)])
    with conn:
        conn.executemany("INSERT INTO bodies VALUES (?, 200, ?, '2026-12-18T12:00:00+00:00')",
                         [(str(n), texts(n)) for n in range(count)])
    return conn


def test_publisher_that_changed_its_language_is_noticed(tmp_path):
    english = base(tmp_path, "retail", "Milk prices rise", lambda n: f"Text {n}")
    assert quality.strange(english, NOW) == {"retail": ["заголовки не на русском, перевода нет"]}
    assert quality.strange(english, NOW + timedelta(days=9)) == {}                       # старые записи не проверяются
    assert quality.strange(base(tmp_path, "bbc", "Milk prices rise", lambda n: ""), NOW) == {}         # переводится


def test_missing_and_repeated_text_is_noticed(tmp_path):
    same = base(tmp_path, "prime", "Новость", lambda n: f"Получайте новости\nТекст {n}")
    assert quality.strange(same, NOW) == {"prime": ["статьи начинаются одинаково: «Получайте новости»"]}
    empty = base(tmp_path, "rbc", "Новость", lambda n: "Текст" if n < 2 else "")
    assert quality.strange(empty, NOW) == {"rbc": ["без текста статьи 10 из 12"]}
    with empty:
        empty.execute("DELETE FROM bodies WHERE text = ''")
    assert quality.strange(empty, NOW) == {}                               # страницы еще не скачивались, как у ТАСС
    assert quality.strange(base(tmp_path, "cbr", "Ставка", lambda n: "", count=3), NOW) == {}
