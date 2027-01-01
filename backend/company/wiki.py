"""Сведения о компании из русской Википедии и Викиданных: чем занимается, официальный сайт, текст статьи, другие
названия, дочерние компании и продукция.

Реестр ФНС не всегда говорит, чем компания занимается. У головной компании холдинга там бывает аренда недвижимости или
управление, у компаний с закрытой отчетностью кода нет совсем. Статья ищется по названию, поэтому берется, только если
название стоит в ее заголовке или первом предложении, а в Викиданных у нее есть сведения, которые бывают у компаний.
Пользователь видит источник в форме и может все исправить. Ключ и регистрация не нужны.
"""

import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import date

import httpx

from backend import factors, vocabulary
from backend.match.quotes import words_of
from backend.match.tags import text_factors
from backend.match.text import morph

WIKI, DATA = "https://ru.wikipedia.org/w/api.php", "https://www.wikidata.org/w/api.php"
SOURCE = "wiki"
HEADERS = {"User-Agent": "news-ranking-research/1.0"}
KIND, SPHERE, SITE, PRODUCT, DAUGHTER = "P31", "P452", "P856", "P1056", "P355"
OF_COMPANY = {SPHERE, PRODUCT, DAUGHTER, "P414", "P1454", "P1128", "P2139"}  # биржа, форма, сотрудники, выручка
# у компаний поменьше бывает указано одно: что это предприятие, компания, фирма или публичная компания
COMPANIES = {"Q6881511", "Q783794", "Q4830453", "Q891723"}
CARD = 'hastemplate:"Компания"'                        # страница с карточкой компании
TITLED = re.compile(r"компания\)$")                   # «Победа (авиакомпания)»: таких сведений в Викиданных у нее нет
ENDED = "P582"
GROUP = "Группа "                                     # «Группа Русагро» в реестре, «Русагро» в Википедии
LABELS = 50                                           # больше объектов за один запрос Викиданные не отдают
# коды, по которым не видно, чем занимается холдинг: аренда и управление недвижимостью, холдинги, управление компаниями
UNCLEAR = ("64.2", "64.9", "68", "70.1", "70.2", "82.9")
# названия сфер, которых нет среди слов для новостей, и код отрасли
CALLED = ((r"пищев\w+ промышл|пивовар|производство (пива|напитк)|рыбо(лов|промышл)|аквакульт", "10"),
          (r"лесн\w+ промышл|целлюлоз|древесин", "16"), (r"телекоммуникац", "61"), (r"компьютерн\w+ безопасн", "62"),
          (r"аграрн|агропромышл|животновод|растениевод|птицевод|свиновод", "01"))
# «торгуется на бирже» и «разработчик и производитель» сферы не называют
ASIDE = re.compile(r"торгов\w+ марк\w+|\w*торгу\w+ на \w+ бирж\w+|разработ\w+ и произво\w+", re.I)
SECTIONS = re.compile(r"деятельн|продук|производств|рынк|структур|описани|актив", re.I)
TEXT_CHARS = 5000                                     # одна часть для модели
TIMEOUT, PATIENCE, HURRY = 5, 15, 4                   # секунд на один ответ, на вопрос с повторами и в поиске компании
SHOWN = 3                                             # статей показывает поиск компании
KEPT = 500                                            # ответов в памяти: черновик спрашивает то же, что и поиск
_cards: dict[tuple[str, bool], dict] = {}                          # форма спрашивает о компании несколько раз
_answers: dict[tuple, dict] = {}
_closed: dict[str, float] = {}                        # до какого момента справочник просил его не спрашивать


class WikiError(RuntimeError):
    """Справочник не ответил. Это не значит, что статьи о компании нет."""


def _ask(http: httpx.Client, url: str, patience: float = PATIENCE, **question) -> dict:
    """Перегруженный справочник молчит или сообщает об этом в поле `error` с кодом 200, поэтому вопрос повторяется.
    На частые вопросы он отвечает кодом 429 и числом секунд, раньше которых спрашивать нельзя: ждут все потоки."""
    key = (url, *sorted(question.items()))
    if key in _answers:
        return _answers[key]
    started = time.monotonic()
    for wait in (1, 2, 4, 0):
        pause = _closed.get(url, 0) - time.monotonic()
        if time.monotonic() - started + pause > patience:
            raise WikiError(f"Википедия просит подождать {round(pause)} с.")
        time.sleep(max(pause, 0))
        try:
            response = http.get(url, params={"format": "json", **question})
            if response.status_code == 429:
                asked = response.headers.get("retry-after", "")
                _closed[url] = time.monotonic() + (int(asked) if asked.isdigit() else wait)
                continue
            answer = response.raise_for_status().json()
            if "error" not in answer:
                if len(_answers) >= KEPT:
                    _answers.clear()
                _answers[key] = answer
                return answer
        except (httpx.HTTPError, ValueError):
            pass
        if time.monotonic() - started + wait > patience:      # справочник недоступен, форма ждать не должна
            break
        time.sleep(wait)
    raise WikiError("Википедия не ответила.")


def _plain(text: str) -> str:
    return " ".join(text.replace("\u0301", "").replace("\u00a0", " ").split())     # «Магни́т» – «Магнит»


def bare(title: str) -> str:
    """Название из заголовка статьи: «DNS (компания)» – «DNS»."""
    return re.sub(r"\s*\([^()]*\)$", "", title)


def short(title: str) -> str:
    """Название, как его пишут в новостях: «Группа «Самолет»» – «Самолет». Другие слова перед кавычками остаются: банк
    «Санкт-Петербург» без слова «банк» стал бы городом."""
    group = re.fullmatch(r"(?:группа(?: компаний)?|гк|компания|холдинг|концерн|корпорация)\s+«([^«»]+)»", bare(title),
                         re.I)
    return group[1] if group else bare(title)


def _names(page: dict, name: str) -> bool:
    """Название компании есть в заголовке статьи или в первом предложении."""
    asked = words_of(name.lower().replace("ё", "е"))
    seen = f"{page['title']} . {_plain(page.get('extract', ''))[:250]}"
    return bool(asked) and f" {asked} " in f" {words_of(seen.lower().replace('ё', 'е'))} "


def _called(entity: dict) -> list[str]:
    """Названия и варианты названия из Викиданных на русском и английском."""
    return [one["value"] for one in (*entity.get("labels", {}).values(),
                                     *(one for found in entity.get("aliases", {}).values() for one in found))]


def _claims(entity: dict, wanted: str) -> list:
    """Действующие сведения: у проданной дочерней компании в Викиданных стоит дата окончания."""
    rows = [row for row in entity.get("claims", {}).get(wanted, [])
            if row.get("rank") != "deprecated" and ENDED not in row.get("qualifiers", {})]
    rows.sort(key=lambda row: row.get("rank") != "preferred")
    return [row["mainsnak"]["datavalue"]["value"] for row in rows if "datavalue" in row.get("mainsnak", {})]


def _pages(http: httpx.Client, patience: float, **asked) -> list[dict]:
    """Страницы с началом статьи: найденные поиском (`gsrsearch`) или с заголовком `titles`."""
    asked |= {"generator": "search", "gsrlimit": 5} if "gsrsearch" in asked else {"redirects": 1}
    found = _ask(http, WIKI, patience, action="query", exlimit=5, inprop="url", prop="extracts|pageprops|info",
                 exintro=1, explaintext=1, **asked).get("query", {}).get("pages", {})
    return sorted(found.values(), key=lambda page: page.get("index", 0))


def _known(http: httpx.Client, pages: list[dict], patience: float) -> list[tuple[dict, dict]]:
    """Страницы вместе с объектами Викиданных. У недавней статьи объекта еще нет, тогда он пустой."""
    ids = [page.get("pageprops", {}).get("wikibase_item", "") for page in pages]
    items = _ask(http, DATA, patience, action="wbgetentities", props="claims|labels|aliases", languages="ru|en",
                 ids="|".join(filter(None, ids))).get("entities", {}) if any(ids) else {}
    return [(page, items.get(one, {})) for page, one in zip(pages, ids)]


def _about(http: httpx.Client, name: str, patience: float = PATIENCE, titled=False,
           chosen=False) -> list[tuple[dict, dict]]:
    """Статьи о компаниях, которые так называются: страница и объект Викиданных. `titled` – верить и слову «компания» в
    скобках заголовка. Так можно, когда статью выбирает пользователь, иначе заводу «Победа» досталась бы
    авиакомпания. Для пользователя (`chosen`) ищутся еще страницы с карточкой компании: по слову «Дымов» обычный поиск
    находит фамилию, а не колбасный завод."""
    with ThreadPoolExecutor(2) as pool:
        extra = pool.submit(_pages, http, patience, gsrsearch=f"{name} {CARD}") if chosen else None
        pages = _pages(http, patience, gsrsearch=name)
    carded = extra.result() if extra else []
    pages += [page for page in carded if page["title"] not in {one["title"] for one in pages}]
    known = _known(http, pages, patience)
    # «Хэдхантер» есть только среди других названий статьи HeadHunter, такие статьи проверяются последними
    called = [pair for pair in known if _names(pair[0], name)]
    called += [pair for pair in known if pair not in called and name.lower() in map(str.lower, _called(pair[1]))]
    company = {page["title"] for page in carded}
    return [(page, entity) for page, entity in called
            if page["title"] in company or OF_COMPANY & entity.get("claims", {}).keys()
            or titled and TITLED.search(page["title"]) or COMPANIES & {one["id"] for one in _claims(entity, KIND)}]


def companies(name: str, http: httpx.Client | None = None) -> list[dict]:
    """Статьи для поиска компании. В реестре нет торговых марок («Билайн») и прежних названий («Русская
    аквакультура»)."""
    found = _about(http or httpx.Client(headers=HEADERS, timeout=TIMEOUT), name, HURRY, titled=True, chosen=True)
    found.sort(key=lambda one: bare(one[0]["title"]).lower() != name.lower())       # точное название выше похожих
    return [{"title": page["title"], "about": first_sentence(_plain(page.get("extract", "")))}
            for page, _ in found[:SHOWN]]


def card(name: str, http: httpx.Client | None = None, chosen=False) -> dict:
    """`title`, `url`, `about` – начало статьи, из Викиданных `spheres`, `products`, `site` и `names` – другие названия
    и дочерние компании. Пустой словарь, если статьи о компании с таким названием нет, `WikiError`, если нет ответа.
    `chosen` – статью с таким заголовком выбрал пользователь, проверять, о компании ли она, уже не нужно."""
    if (name, chosen) in _cards:
        return _cards[name, chosen]
    http = http or httpx.Client(headers=HEADERS, timeout=TIMEOUT)
    if chosen:
        pages = _pages(http, PATIENCE, titles=name.replace("|", " "))
        found = _known(http, [page for page in pages if "missing" not in page], PATIENCE)
    else:
        found = _about(http, name, titled=bool(TITLED.search(name)))
    for page, entity in found:
        linked = {kind: [value["id"] for value in _claims(entity, kind)] for kind in (SPHERE, PRODUCT, DAUGHTER)}
        asked = [one for ids in linked.values() for one in ids][:LABELS]
        labels = _ask(http, DATA, action="wbgetentities", props="labels", languages="ru",
                      ids="|".join(dict.fromkeys(asked))).get("entities", {}) if asked else {}
        spheres, products, daughters = ([labels[one]["labels"]["ru"]["value"] for one in ids
                                         if labels.get(one, {}).get("labels", {}).get("ru")] for ids in linked.values())
        site = re.sub(r"/en/?$", "/", next(iter(_claims(entity, SITE)), ""))          # русская версия сайта
        _cards[name, chosen] = {"title": page["title"], "url": page.get("fullurl", ""), "spheres": spheres,
                                "about": _plain(page.get("extract", "")), "products": products, "site": site,
                                "names": other_names(name, _called(entity) + daughters)}
        return _cards[name, chosen]
    return card(name.removeprefix(GROUP), http) if name.startswith(GROUP) else {}


def regions(known: dict) -> list[str]:
    """Регионы, названные в начале статьи: у компании без записи в реестре взять их больше неоткуда."""
    return [factor.partition(":")[2] for factor in text_factors(known["about"]) if factor.startswith("region:")]


def other_names(name: str, found: list[str]) -> list[str]:
    """Названия, по которым компанию еще можно найти в новостях. Лишние не берутся: «ПАО Магнит» находится и по слову
    «Магнит», а «Победа» и «Россия» – обычные слова, такую дочернюю компанию пользователь вписывает сам."""
    kept = [words_of(bare(name).lower())]
    result = []
    for one in sorted(dict.fromkeys(re.sub(r"\s*\([^()]*\)|[«»„“”\"]", "", one).strip() for one in found), key=len):
        words = words_of(one.lower())
        common = " " not in words and any("Orgn" not in form.tag for form in morph().parse(words) if form.is_known)
        if 2 < len(words) <= 60 and not common and not any(f" {known} " in f" {words} " for known in kept):
            kept.append(words)
            result.append(one)
    return result


def products(known: dict) -> list[dict]:
    """Продукция из Викиданных в виде фактов профиля."""
    return [{"value": one, "source": SOURCE, "terms": [one]} for one in known.get("products", [])]


def first_sentence(about: str) -> str:
    """Чем занимается компания: первое предложение статьи без скобок и без названия перед тире. Точка в «им. Кирова» не
    конец предложения, а тире в «Вкусно – и точка» – часть названия."""
    about = re.sub(r"\s*\([^()]*\)", "", about)
    sentence = re.split(r"(?<=[^\W\d_]{3}[.])\s+(?=[А-ЯA-Z])", about, maxsplit=1)[0]
    says = re.sub(r"^(?:«[^»]*»|[^«])*?\s[—–-]\s", "", sentence).strip(" .")
    return says[:1].upper() + says[1:] + "." if says else ""


def _told(text: str) -> Counter:
    """Факторы отраслей и подотраслей, о которых говорит текст, и число слов о каждом."""
    text = ASIDE.sub(" ", text)
    seen = Counter({factor: sum(word not in ("промышленность", "производство") for word in found)      # у любого завода
                    for factor, found in text_factors(text).items() if factor.startswith(("industry:", "branch:"))})
    for said, code in CALLED:
        seen[factors.field_of(code)] += bool(re.search(said, text, re.I))
    return +seen


def sphere(known: dict) -> str:
    """Код ОКВЭД сферы, о которой чаще говорят сферы из Викиданных, первое предложение и начало статьи. Слова до первой
    запятой считаются еще дважды: «судоходная компания, лидер перевозки нефти и газа» нефть не добывает. Сначала
    выбирается отрасль вместе с ее подотраслями, затем подотрасль внутри нее. Сфера из Викиданных – один голос, сколько
    бы слов в ней ни совпало, а первая весит больше остальных. Если отрасль назвала языковая модель (`industry`), по
    словам выбирается только подотрасль."""
    words = vocabulary.load()
    count, parent = Counter(), {key: factors.industry_of(entry["okved"][0]) for key, entry in words["branches"].items()}
    for number, name in enumerate(known["spheres"]):  # сферу указал редактор, это надежнее отдельных слов
        told = _told(name)
        for factor in told:
            count[factor] += (2 if number else 3) / len(told)
    opening = first_sentence(known["about"])
    for text in (*[opening.partition(",")[0]] * 2, opening, known["about"]):
        count += _told(text)
    totals = Counter({key: count[factors.industry(key)] for key in words["industries"]})
    for key, industry in parent.items():
        totals[industry] += count[factors.branch(key)]
    industry, seen = totals.most_common(1)[0]
    if not (industry := known.get("industry") or (industry if seen else "")):
        return ""
    branch = max((key for key in parent if parent[key] == industry), key=lambda key: count[factors.branch(key)],
                 default="")
    entry = words["branches"][branch] if branch and count[factors.branch(branch)] else words["industries"][industry]
    return entry["okved"][0]


def clear(okved: str) -> bool:
    """Видно ли по коду ОКВЭД, чем занимается компания."""
    return bool(factors.industry_of(okved)) and not okved.startswith(UNCLEAR)


def article(title: str, http: httpx.Client | None = None) -> str:
    """Начало статьи и разделы о деятельности, продукции и рынках. Без ответа текст пустой: факты дадут сайт и отчет."""
    http = http or httpx.Client(headers=HEADERS, timeout=TIMEOUT)
    try:
        found = _ask(http, WIKI, action="query", titles=title, prop="extracts", explaintext=1).get("query", {})
    except WikiError:
        return ""
    text = next(iter(found.get("pages", {}).values()), {}).get("extract", "")
    head, *parts = re.split(r"\n(?===+ )", text)
    wanted = [part for part in parts if SECTIONS.search(part.partition("\n")[0])]
    lines = [_plain(line) for part in (head, *wanted) for line in part.splitlines() if line.strip()]
    return "\n".join(lines)[:TEXT_CHARS]


def source(known: dict) -> dict:
    return {"id": SOURCE, "title": f"Википедия: {known['title']}", "url": known["url"],
            "accessed": date.today().isoformat()}
