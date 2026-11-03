from backend.config import REPO_ROOT, Settings


def test_data_dir_default(monkeypatch):
    monkeypatch.delenv("COMPANY_DATA_DIR", raising=False)
    assert Settings(_env_file=None).company_data_dir == REPO_ROOT / "data"


def test_data_dir_from_env(monkeypatch, tmp_path):
    monkeypatch.setenv("COMPANY_DATA_DIR", str(tmp_path))
    assert Settings(_env_file=None).company_data_dir == tmp_path


def test_news_db_default(monkeypatch):
    monkeypatch.delenv("NEWS_DB_PATH", raising=False)
    assert Settings(_env_file=None).news_db_path == REPO_ROOT / "news.db"
