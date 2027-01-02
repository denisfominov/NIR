"""Профили сервиса: 24 профиля эксперимента и то, что добавил или исправил пользователь.

Правки лежат отдельно от `data/companies`, в папке `companies` рядом с базой новостей. Эксперимент ее не читает,
поэтому правка профиля на странице не меняет отчет. Файл с тем же id заменяет исходный профиль, без него
возвращается исходный.
"""

import logging
from datetime import date, timedelta
from functools import cache
from pathlib import Path

from backend.company import catalog
from backend.company.load import load_profile, load_profiles
from backend.company.schema import FACT_GROUPS, CompanyProfile, Fact, Source
from backend.config import get_settings

FRESH = timedelta(days=180)      # после этого срока сервис просит проверить профиль: компании меняют продукцию и рынки


def folder() -> Path:
    return get_settings().news_db_path.with_name("companies")


def profiles() -> dict[str, CompanyProfile]:
    return {key: with_competitors(company) for key, company in (load_profiles() | _own()).items()}


def _own() -> dict[str, CompanyProfile]:
    """Правки пользователя. Файл, который не читается, пропускается: иначе не открылась бы ни одна компания."""
    found = {}
    for path in sorted(folder().glob("*.json")):
        try:
            found[path.stem] = load_profile(path)
        except ValueError as error:
            _warn(path.name, str(error))
    return found


@cache                                                    # профили читаются при каждом запросе, писать хватит один раз
def _warn(name: str, error: str) -> None:
    logging.getLogger("uvicorn.error").warning("профиль %s не прочитан: %s", name, error)


def with_competitors(company: CompanyProfile) -> CompanyProfile:
    """Если конкуренты в профиле не указаны, они берутся из справочника по коду ОКВЭД. В файл они попадут, только когда
    пользователь сохранит профиль в форме."""
    if company.competitors is not None:
        return company
    names = [company.name, *company.aliases]
    found = [Fact(**fact) for fact in catalog.competitors([company.okved, *company.okved_extra], names)]
    known = found and all(source.id != catalog.SOURCE for source in company.sources)
    return company.model_copy(update={"competitors": found, "sources": company.sources + (
        [Source(**catalog.source())] if known else [])})


def origin(company_id: str) -> str:
    """`added` – добавлена пользователем, `edited` – исправлен исходный профиль, пустая строка – исходный."""
    if not (folder() / f"{company_id}.json").exists():
        return ""
    return "edited" if company_id in load_profiles() else "added"


def checked(company: CompanyProfile) -> date:
    """Когда профиль проверяли: последнее сохранение в форме, а у исходного – дата обращения к источникам."""
    own = folder() / f"{company.id}.json"
    return date.fromtimestamp(own.stat().st_mtime) if own.exists() else \
        max(one.accessed for one in company.sources if one.id != catalog.SOURCE)


def check(raw: dict) -> CompanyProfile:
    """Профиль из формы, проверенный по схеме. Источники «пользователь» и «справочник отрасли» форма не присылает: они
    добавляются, если на них ссылаются факты."""
    sources = [source for source in raw.get("sources") or [] if source.get("id") != catalog.SOURCE]
    cited = {fact.get("source") for group in (*FACT_GROUPS, "competitors", "topics") for fact in raw.get(group) or []}
    if (not sources or "user" in cited) and not any(source.get("id") == "user" for source in sources):
        sources = [*sources, {"id": "user", "title": "Указано пользователем", "accessed": date.today().isoformat()}]
    if catalog.SOURCE in cited:
        sources = [*sources, catalog.source()]
    return CompanyProfile.model_validate({**raw, "sources": sources})


def write_whole(path: Path, content: bytes) -> None:
    """Файл заменяется целиком: сбой посреди записи не испортит прежний."""
    part = path.with_suffix(".part")
    part.write_bytes(content)
    part.replace(path)


def save(company: CompanyProfile) -> None:
    folder().mkdir(exist_ok=True)
    write_whole(folder() / f"{company.id}.json", (company.model_dump_json(indent=2) + "\n").encode())


def remove(company_id: str) -> None:
    """Удаляет правки пользователя: добавленная компания исчезает, исправленный профиль становится исходным."""
    (folder() / f"{company_id}.json").unlink(missing_ok=True)
