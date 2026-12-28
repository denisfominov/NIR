"""Насколько верно черновик профиля определяет отрасль и названия: по одному реестру ФНС и вместе с Википедией.

Верной считается отрасль проверенного профиля из `data/companies`. Второй набор – 30 других крупных компаний, их отрасли
записаны до запуска, правило выбора сферы (`backend/company/wiki.py`) по ним не настраивалось. Первый запуск дал на них
22 верных ответа. Потом признаками компании стали число сотрудников и выручка (замечено на «Авито», здесь его нет), и
верных стало 23. Названия сравниваются на новостях dev: сколько новостей, где компания названа, находит черновик, если
верный ответ – названия из проверенного профиля. Поиск статьи по другим названиям («Хэдхантер») и без слова «Группа»
добавлен после первого такого сравнения. Еще проверяется, отдает ли программе текст сайт, адрес которого указан в
Викиданных. Нужны база новостей и сеть, ответы источников меняются со временем. Запуск, около четырех минут:
`uv run python -m backend.eval.profile_sources`, результат в `results/profile-sources.md`.
"""

import time
from concurrent.futures import ThreadPoolExecutor

from backend import factors
from backend.company import draft, registry, wiki
from backend.company.load import load_profiles
from backend.eval.report import RESULTS, SLICES
from backend.eval.slice import load_set
from backend.match.links import news_text
from backend.match.text import PhraseMatcher, ambiguous

PAUSE = 1                                                # Википедия отказывает при частых запросах
INN = {                                                  # в профилях эксперимента указан не у всех
    "aeroflot": "7712040126", "cherkizovo": "7718560636", "headhunter": "3900016369", "interrao": "2320109650",
    "k2tool": "7810704907", "kamaz": "1650032058", "lenta": "3906399157", "lsr": "7838360491", "lukoil":
    "7708004767", "mts": "7740000076", "nornickel": "8401005730", "pik": "7713011336", "polyus": "7703389295",
    "positive": "9718077239", "promomed": "9702034818", "rusagro": "5003077160", "rushydro": "2460066195",
    "sollers": "3528079131", "sovcomflot": "7702060116", "tatneft": "1644003838", "uac": "7708619320"}
OTHERS = {
    "oil_gas": ["Роснефть", "Газпром нефть", "Сургутнефтегаз"],
    "finance": ["ВТБ", "Московская биржа", "Ингосстрах"],
    "it_telecom": ["МегаФон", "Вымпелком", "1С"],
    "metals_mining": ["НЛМК", "Евраз", "Трубная металлургическая компания", "Мечел"],
    "chemicals_pharma": ["Еврохим", "КуйбышевАзот", "Нижнекамскнефтехим", "Р-Фарм", "Биокад"],
    "food_agro": ["Мираторг", "Эфко"],
    "trade": ["Дикси", "Wildberries", "Красное и белое"],
    "power_utilities": ["Т Плюс", "Юнипро"],
    "transport_logistics": ["Аэропорт Шереметьево", "Уральские авиалинии"],
    "manufacturing": ["Силовые машины", "Калашников"],
    "construction_realty": ["Мостотрест"],
}


def card(name: str) -> dict:
    """Статья о компании. Молчание Википедии – не ошибка черновика, поэтому вопрос повторяется через полминуты."""
    for _ in range(4):
        try:
            return wiki.card(name)
        except wiki.WikiError:
            time.sleep(30)
    raise SystemExit("Википедия не отвечает, запустите проверку позже.")


def label(okved: str) -> str:
    return factors.industry_label(factors.industry_of(okved)) or "не определена"


def mentions(names: list[str], news) -> set[str]:
    """Новости, в которых есть одно из названий. Правило то же, что в M3."""
    matcher = PhraseMatcher({"name": names}, strict=[name for name in names if ambiguous(name)])
    return {item["id"] for item in news if matcher.find(news_text(item)[1])}


def experiment(news) -> tuple[list[tuple[str, str, str, str]], list[tuple]]:
    """Для компаний эксперимента: 1) название, верная отрасль, отрасль по реестру и отрасль черновика; 2) сколько
    новостей называют компанию и сколько из них видно по названию из реестра и вместе с Викиданными."""
    rows, named = [], []
    for company in load_profiles().values():
        record = registry.record(company.inn or INN[company.id])
        listed = record.okved if wiki.clear(record.okved) else ""
        title = registry.tidy(record.title)
        ready, about = draft.with_article(record, card(title))
        found = ready.okved if wiki.clear(ready.okved) else ""             # неясный код форма тоже не принимает
        rows.append((company.name, label(company.okved), label(listed), label(found)))
        right = mentions([company.name, *company.aliases], news)
        alone, both = mentions([title], news), mentions([title, *about.get("names", [])], news)
        named.append((company.name, title, ", ".join(about.get("names", [])), ", ".join(about.get("products", [])),
                      len(right), len(alone & right), len(both & right), len(both - right)))
        time.sleep(PAUSE)
    return rows, named


def others() -> list[tuple[str, str, str, str]]:
    """То же для других компаний, где проверяется одна Википедия: у ИНН по названию бывает несколько владельцев."""
    rows = []
    for key, names in OTHERS.items():
        for name in names:
            known = card(name)
            rows.append((name, factors.industry_label(key), known.get("title", "статья не найдена"),
                         label(wiki.sphere(known)) if known else "не определена"))
            time.sleep(PAUSE)
    return rows


def read_site(company) -> tuple[str, str, str]:
    """Название, адрес сайта из Викиданных и сколько знаков текста с него получено или почему текста нет."""
    site = card(registry.tidy(registry.record(company.inn or INN[company.id]).title)).get("site", "")
    if not site:
        return company.name, "нет адреса", "–"
    try:
        return company.name, site, str(len(draft.site_text(site)))
    except draft.SiteError as error:
        return company.name, site, str(error)


def count(rows, column: int) -> str:
    right = sum(row[column] == row[1] for row in rows)
    empty = sum(row[column] == "не определена" for row in rows)
    return f"верно {right} из {len(rows)}, не определена {empty}, неверно {len(rows) - right - empty}"


def table(head: list[str], rows) -> list[str]:
    return ["", "| " + " | ".join(head) + " |", "|---" * len(head) + "|",
            *("| " + " | ".join(map(str, row)) + " |" for row in rows)]


def main() -> None:
    news, _, _ = load_set(SLICES / "dev.json")
    (own, named), new = experiment(news), others()
    with ThreadPoolExecutor(4) as pool:                   # статьи уже в памяти, к каждому сайту один запрос
        sites = list(pool.map(read_site, load_profiles().values()))
    known = [row for row in sites if row[2] != "–"]
    total, alone, both, extra = (sum(row[column] for row in named) for column in (4, 5, 6, 7))
    text = "\n".join([
        "# Отрасль и названия в черновике профиля", "",
        f"Компании эксперимента, один реестр ФНС: {count(own, 2)}.",
        f"Компании эксперимента, реестр и Википедия: {count(own, 3)}.",
        f"Другие компании, одна Википедия: {count(new, 3)}.", "",
        f"Новости dev, где компания названа: {total}. По названию из реестра видно {alone}, вместе с названиями из "
        f"Викиданных – {both}, лишних при этом {extra}. Другие названия нашлись у {sum(bool(row[2]) for row in named)} "
        f"компаний из {len(named)}, продукция – у {sum(bool(row[3]) for row in named)}.", "",
        f"Адрес сайта есть в Викиданных у {len(known)} компаний, "
        f"текст получен с {sum(row[2].isdigit() for row in known)}.",
        *table(["Компания", "Отрасль", "По реестру", "Реестр и Википедия"], own),
        *table(["Другая компания", "Отрасль", "Статья", "По Википедии"], new),
        *table(["Компания", "Название из реестра", "Другие названия из Викиданных", "Продукция из Викиданных",
                "новостей с названием", "видно по реестру", "вместе с Викиданными", "лишних"], named),
        *table(["Компания", "Сайт", "Знаков текста или причина отказа"], sites), ""])
    (RESULTS / "profile-sources.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
