"""Профиль компании из открытых источников.

Каждый факт профиля ссылается на источник из списка `sources`, чтобы любое поле можно было проверить по ссылке. У
факта, который ввел пользователь сервиса, источник `user` без ссылки.
`okved` – код основного вида деятельности бизнеса. У холдинга в реестре обычно 64.20, поэтому берется код основной
операционной компании группы. `region` – регион регистрации, `operating_regions` – регионы, где стоят производства и
магазины. Отрасль, регионы, страны и темы берутся только из словаря (`backend/vocabulary.json`): свободный текст не
совпал бы с разметкой новостей.
"""

import re
from datetime import date
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from backend import factors, vocabulary

OKVED = re.compile(r"^\d{2}(\.\d{1,2}){0,3}$")
INN = re.compile(r"^(\d{10}|\d{12})$")
SLUG = re.compile(r"^[a-z0-9][a-z0-9_-]*$")
FACT_GROUPS = ("products", "inputs", "markets", "customers", "suppliers")


class Size(StrEnum):
    micro = "micro"
    small = "small"
    medium = "medium"
    large = "large"


class Source(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=SLUG.pattern)
    title: str = Field(min_length=1)
    url: str | None = Field(default=None, pattern=r"^https?://")
    accessed: date


class Fact(BaseModel):
    """Утверждение о компании, источник, где оно написано, и короткие фразы для поиска в новостях.

    `value` – текст для человека, `terms` – то, что ищется в новости («апатитовый концентрат», «NPK»).
    """

    model_config = ConfigDict(extra="forbid")

    value: str = Field(min_length=1)
    source: str
    terms: list[str] = []


USUAL = "типично для отрасли"            # причина темы, которую сервис поставил по отрасли, а пользователь не выбирал


class Topic(BaseModel):
    """Тема из словаря, к которой компания чувствительна, и почему."""

    model_config = ConfigDict(extra="forbid")

    key: str
    reason: str = Field(min_length=1)
    source: str

    @field_validator("key")
    @classmethod
    def known_topic(cls, key):
        if key not in factors.MACRO:
            raise ValueError(f"темы {key!r} нет в словаре")
        return key


class CompanyProfile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=SLUG.pattern)
    name: str = Field(max_length=200, pattern=r"\S")
    aliases: list[str] = []
    inn: str | None = Field(default=None, pattern=INN.pattern)
    ticker: str | None = None
    size: Size | None = None
    okved: str
    okved_extra: list[str] = []
    region: str = ""                                  # пустой, если региона нет в словаре
    operating_regions: list[str] = []
    description: str = ""
    products: list[Fact] = []
    inputs: list[Fact] = []
    markets: list[Fact] = []
    countries: list[str] = []
    customers: list[Fact] = []
    suppliers: list[Fact] = []
    competitors: list[Fact] | None = None             # None – не указаны, сервис предложит их по виду деятельности
    topics: list[Topic] = []
    finance: str = Field(default="", max_length=600)  # куда уходят деньги. На отбор не влияет, нужно разбору влияния
    exclude: list[str] = []                           # новости с этими фразами сервис не показывает
    sources: list[Source] = Field(min_length=1)

    @field_validator("okved", "okved_extra")
    @classmethod
    def okved_format(cls, value):
        codes = value if isinstance(value, list) else [value]
        for code in codes:
            if not OKVED.match(code):
                raise ValueError(f"код ОКВЭД {code!r} не в виде NN.NN")
        return value

    @field_validator("region", "operating_regions")
    @classmethod
    def known_regions(cls, value):
        names = value if isinstance(value, list) else [value]
        unknown = [name for name in names if name and name not in vocabulary.load()["regions"]]
        if unknown:
            raise ValueError(f"регионов нет в словаре: {', '.join(unknown)}")
        return value

    @field_validator("countries")
    @classmethod
    def known_countries(cls, names):
        unknown = [name for name in names if name not in vocabulary.load()["countries"]]
        if unknown:
            raise ValueError(f"стран нет в словаре: {', '.join(unknown)}")
        return names

    @model_validator(mode="after")
    def sources_exist(self):
        known = [source.id for source in self.sources]
        if len(set(known)) != len(known):
            raise ValueError("id источников повторяются")
        cited = [item.source for group in (*FACT_GROUPS, "competitors", "topics")
                 for item in getattr(self, group) or []]
        missing = sorted(set(cited) - set(known))
        if missing:
            raise ValueError(f"ссылки на неизвестные источники: {', '.join(missing)}")
        return self

    @property
    def industry(self):
        """Отрасль словаря по основному ОКВЭД."""
        return factors.industry_of(self.okved)
