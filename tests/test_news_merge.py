from backend.news.collect import collect_feeds
from backend.news.merge import merge
from backend.news.store import connect
from tests.test_news_store import feed, raw


def test_cloud_news_fill_the_gap_once(tmp_path):
    local = connect(tmp_path / "local.db")
    cloud = connect(tmp_path / "cloud.db")
    both = raw("a", "tass", "Central bank kept the key rate at 14 percent", hours_ago=5)
    collect_feeds(local, fetch=feed(both))
    # пока ноутбук спал, облачный сборщик увидел ту же новость в другой ленте и новость, которой локально нет
    collect_feeds(cloud, fetch=feed(both, raw("b", "interfax", "Bank of Russia kept the key rate at 14 percent", 6),
                                    raw("c", "interfax", "Oil prices rose", hours_ago=4)))
    with cloud:
        cloud.execute("INSERT INTO bodies VALUES ('c', 200, 'Brent rose 2%', 't'), ('b', 403, '', 't')")
    cloud.close()

    found = merge(local, tmp_path / "cloud.db")
    assert (found["items"], found["runs"], found["bodies"]) == (2, 1, 1) and found["earliest"] < both["published_at"]
    assert merge(local, tmp_path / "cloud.db") == {"items": 0, "earliest": "", "runs": 0, "bodies": 0}
    sizes = dict(local.execute("SELECT main_item_id, size FROM news_groups").fetchall())
    assert sizes == {"b": 2, "c": 1}                                  # повторы из разных баз склеились
    assert local.execute("SELECT COUNT(*) FROM collect_runs").fetchone()[0] == 2
    assert dict(local.execute("SELECT item_id, text FROM bodies").fetchall()) == {"c": "Brent rose 2%"}
