"""Загрузка профилей компаний из `data/companies/*.json`, по файлу на компанию."""

from pathlib import Path

from backend.company.schema import CompanyProfile
from backend.config import get_settings


def companies_dir():
    return get_settings().company_data_dir / "companies"


def load_profile(path: Path) -> CompanyProfile:
    profile = CompanyProfile.model_validate_json(path.read_text(encoding="utf-8"))
    if profile.id != path.stem:
        raise ValueError(f"{path.name}: id {profile.id!r} не совпадает с именем файла")
    return profile


def load_profiles(folder: Path | None = None) -> dict[str, CompanyProfile]:
    """Все профили папки по id, в порядке имен файлов. Ошибка в любом файле останавливает загрузку."""
    folder = folder or companies_dir()
    return {profile.id: profile for profile in map(load_profile, sorted(folder.glob("*.json")))}
