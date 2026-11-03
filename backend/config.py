from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=REPO_ROOT / ".env", extra="ignore")

    company_data_dir: Path = REPO_ROOT / "data"
    news_db_path: Path = REPO_ROOT / "news.db"


@lru_cache
def get_settings():
    return Settings()
