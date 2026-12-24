"""Профили сервиса: 24 профиля эксперимента и то, что добавил или исправил пользователь.

Правки лежат отдельно от `data/companies`, в папке `companies` рядом с базой новостей. Эксперимент ее не читает,
поэтому правка профиля на странице не меняет отчет. Файл с тем же id заменяет исходный профиль, без него
возвращается исходный.
"""

from datetime import date
from pathlib import Path

from backend.company.load import load_profiles
from backend.company.schema import FACT_GROUPS, CompanyProfile
from backend.config import get_settings


def folder() -> Path:
    return get_settings().news_db_path.with_name("companies")


def profiles() -> dict[str, CompanyProfile]:
    return load_profiles() | load_profiles(folder())


def origin(company_id: str) -> str:
    """`added` – добавлена пользователем, `edited` – исправлен исходный профиль, пустая строка – исходный."""
    if not (folder() / f"{company_id}.json").exists():
        return ""
    return "edited" if company_id in load_profiles() else "added"


def save(raw: dict) -> CompanyProfile:
    """Проверяет профиль по схеме и сохраняет. Источник `user` добавляется, если на него ссылаются факты или других
    источников нет."""
    sources = raw.get("sources") or []
    cited = {fact.get("source") for group in (*FACT_GROUPS, "topics") for fact in raw.get(group) or []}
    if (not sources or "user" in cited) and not any(source.get("id") == "user" for source in sources):
        sources = [*sources, {"id": "user", "title": "Указано пользователем", "accessed": date.today().isoformat()}]
    company = CompanyProfile.model_validate({**raw, "sources": sources})
    folder().mkdir(exist_ok=True)
    (folder() / f"{company.id}.json").write_text(company.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return company


def remove(company_id: str) -> None:
    """Удаляет правки пользователя: добавленная компания исчезает, исправленный профиль становится исходным."""
    (folder() / f"{company_id}.json").unlink(missing_ok=True)
