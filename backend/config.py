"""Настройки сервиса: переменные окружения и файл `.env`, описание каждой в `docs/setup.md`."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=REPO_ROOT / ".env", extra="ignore")

    company_data_dir: Path = REPO_ROOT / "data"
    news_db_path: Path = REPO_ROOT / "news.db"

    # языковая модель: off или любой OpenAI-совместимый сервер, см. backend/llm/client.py
    llm_backend: str = "off"
    llm_base_url: str = "http://localhost:11434/v1"
    llm_model: str = "qwen2.5:14b-instruct"
    # модель-судья для разметки, другого семейства, чем в M4, см. backend/eval/judge.py
    judge_model: str = "gemma2:9b"
    # вторая модель размечает те же пары, чтобы проверить, зависит ли порядок методов от судьи
    second_judge_model: str = "qwen2.5:14b-instruct"
    llm_api_key: str = ""
    # после каждого сбора модель заранее читает новости всех компаний, см. backend/service/ahead.py
    read_ahead: bool = True
    llm_cache_path: Path = REPO_ROOT / "llm_cache.db"
    # модель эмбеддингов для M2 на том же сервере, пустая строка – M2 выключен, см. backend/match/dense.py
    embed_model: str = ""
    # ключ API Чекко: сайт и контракты новой компании, пустая строка – без них, см. backend/company/checko.py
    checko_api_key: str = ""


@lru_cache
def get_settings():
    return Settings()
