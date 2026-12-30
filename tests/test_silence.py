from datetime import datetime, timedelta, timezone

import pytest

from backend.news import silence
from backend.news.store import connect, save_items

MOSCOW = timezone(timedelta(hours=3))


def at(day, hour, month=12):
    return datetime(2026, month, day, hour, tzinfo=MOSCOW)


@pytest.mark.parametrize("start, end, hours", [
    (at(24, 12), at(24, 15), 3), (at(25, 18), at(28, 9), 15),               # с вечера пятницы до утра понедельника
    (at(26, 10), at(27, 20), 0), (at(30, 12), at(31, 23), 12)])             # выходные, 31 декабря
def test_only_working_hours_count(start, end, hours):
    assert silence.working_hours(start, end) == hours


def test_source_is_compared_with_its_own_habit(tmp_path):
    """Источник, который пишет раз в неделю, через два дня не молчит, а ежедневный – уже молчит."""
    conn = connect(tmp_path / "news.db")
    published = {"daily": [at(day, 9) for day in (14, 15, 16, 17, 18, 21, 22)],
                 "weekly": [at(day, 9, month) for day, month in ((26, 11), (3, 12), (10, 12), (17, 12), (22, 12))],
                 "new": [at(22, 9)], "live": [at(day, 9) for day in (21, 22, 23, 24, 25)]}
    save_items(conn, [{"id": f"{source}{i}", "source_id": source, "source": source, "country": "RU", "official": False,
                       "url": f"https://{source}.example/{i}", "title": f"Новость {i}", "summary": "", "body": "",
                       "has_text": False, "published_at": moment.astimezone(timezone.utc).isoformat(),
                       "fetched_at": moment.astimezone(timezone.utc).isoformat()}
                      for source, moments in published.items() for i, moment in enumerate(moments)])
    conn.commit()
    assert silence.silent(conn, at(25, 12)) == {"daily": {"hours": 75, "usual": 24.0}}
