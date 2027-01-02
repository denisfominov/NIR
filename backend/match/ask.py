"""Ответ на вопрос пользователя по найденным новостям.

Модель получает несколько новостей с номерами и отвечает только по ним. Каждое утверждение она привязывает к одной
новости и к цитате из нее. Код принимает утверждение, если цитата в новости есть, а в самом утверждении нет чисел,
которых нет в этой новости. Дату выхода новости модель видит рядом с номером и может назвать. Если не принято ни одно
утверждение, сервис пишет, что ответа в новостях нет.

Вопрос о цене или курсе – о последнем значении, а модель начинала ответ с любого: из обзора «Июль 2026» взяла цену нефти
на 1 июля. Поэтому прошлую дату значения дописывает код, а из одинаковых утверждений с разными числами первым ставит
свежее.
"""

import re
from datetime import date
from pathlib import Path

from backend.company.schema import CompanyProfile
from backend.llm.client import parse_json
from backend.match.links import news_text
from backend.match.quotes import NUMBER, confirmed, contains, normalize, numbers, tidy
from backend.match.text import SENTENCE, inside
from backend.news.sources import origin

PROMPT_VERSION = "ask_v1"
PROMPT = (Path(__file__).resolve().parents[1] / "llm" / "prompts" / f"{PROMPT_VERSION}.md").read_text(encoding="utf-8")
NEWS = 8                   # по скольким новостям отвечает модель: вместе с ответом они помещаются в ее контекст
CHARS = 700                # начало каждой новости
MOST = 4                   # утверждений в ответе
MONTHS = "января февраля марта апреля мая июня июля августа сентября октября ноября декабря".split()
AS_OF = re.compile(rf"\bна (\d{{1,2}}) ({'|'.join(MONTHS)})(?: (\d{{4}}) года)?", re.IGNORECASE)
OLD = 7                    # через сколько дней значение считается прошлым
SHORT, LONG = 5, 240       # цитата короче пяти слов показывается целым предложением, если оно не длиннее 240 знаков
WHOLE = re.compile(r"(?<=[.!?…])\s+(?![а-яa-z])|\n+")      # граница предложений, но не «на август 2026 г. показали»
NAMES = "январь февраль март апрель май июнь июль август сентябрь октябрь ноябрь декабрь".split()
STEMS = "|".join(name.rstrip("ьй") for name in NAMES if name != "май")
DATED = re.compile(rf"\b(?:(?:{STEMS})\w*|ма[йяе]|20\d\d|год[ау]?|вчера)\b", re.IGNORECASE)
# обзоры прошлых месяцев, которые выходят в конце года: «Июль 2026: перебои с топливом», «...: итоги мая 2026-го»
REVIEW = re.compile(rf"^(?:{'|'.join(NAMES)}) 20\d\d: |\bитоги (?:{'|'.join(MONTHS)}) 20\d\d", re.IGNORECASE)


def _text(item) -> str:
    return news_text(item)[1][:CHARS]


def _undated(text: str, item) -> str:
    """Утверждение без даты выхода новости: этих чисел в самом тексте может не быть."""
    year, month, day = map(int, item["published_at"][:10].split("-"))
    return re.sub(rf"\b{day} {MONTHS[month - 1]}( {year})?", "", text)


def without_reviews(question: str, items) -> list[dict]:
    """Новости, по которым стоит отвечать. Обзор прошлого месяца нужен, только если в вопросе названо время: иначе
    нынешнюю цену нефти модель возьмет из июля."""
    return items if DATED.search(question) else [item for item in items if not REVIEW.search(item["title"])]


def messages(company: CompanyProfile, question: str, items) -> list[dict]:
    news = "\n\n".join(f"[{n}] {item['published_at'][:10]}{origin(item)}. {_text(item)}"
                       for n, item in enumerate(items, 1))
    user = f"Компания: {company.name}\n{company.description}\n\nНовости:\n{news}\n\nВопрос: {question}"
    return [{"role": "system", "content": PROMPT}, {"role": "user", "content": user}]


def answer(client, company: CompanyProfile, question: str, items) -> dict:
    return checked(client.chat(messages(company, question, items)), question, items)


def written(reply: str) -> str:
    """Начало ответа, который модель еще пишет, до последнего законченного утверждения."""
    end = reply.rfind("}")
    return f"{reply[:end + 1]}]}}" if end > 0 else ""


def _source(point: dict, text: str, question: str, items) -> tuple[dict, str] | None:
    """Новость и цитата, на которых держится утверждение. Цитата бывает верной, а номер – от соседней новости: тогда
    берется та из прочитанных, где она стоит дословно."""
    number, quote = point.get("news"), tidy(point.get("quote"))
    named = items[number - 1] if isinstance(number, int) and 1 <= number <= len(items) else None
    if named is None or not text or not quote:
        return None
    others = [item for item in items if " " in quote and contains(normalize(_text(item)), normalize(quote))]
    for item in (named, *others):
        said = confirmed(_text(item), quote)
        if said and numbers(_undated(text, item)) <= numbers(f"{_text(item)} {question}"):
            return item, said
    return None


def _sentence(text: str, quote: str, border=SENTENCE) -> str:
    return next((one for one in border.split(text) if contains(normalize(one), normalize(quote))), "")


def _shown(item, quote: str) -> str:
    """По цитате «частота покупок» не понять, следует ли утверждение из новости: вместо нее показывается предложение."""
    sentence = _sentence(news_text(item)[1], quote, WHOLE).strip(" .…")
    return sentence if sentence and len(quote.split()) < SHORT and len(sentence) <= LONG else quote


def _past(item, quote: str) -> str:
    """«На 1 июля 2026 года», если к этому дню относится значение в предложении с цитатой, а новость вышла позже."""
    if not (found := AS_OF.search(_sentence(_text(item), quote))):
        return ""
    published = date.fromisoformat(item["published_at"][:10])
    try:
        day = date(int(found[3] or published.year), MONTHS.index(found[2].lower()) + 1, int(found[1]))
    except ValueError:
        return ""
    return found[0].lower() if (published - day).days > OLD else ""


def _newest_first(kept: list[dict]) -> list[dict]:
    """«Brent стоит $90,5» и «Brent стоит $90,8» – одно значение в разные дни, выше ставится свежее. Прогноз или событие
    сказаны другими словами и остаются там, куда их поставила модель. Значения за прошлые дни идут последними."""
    order = list(kept)
    for said in {one["said"] for one in kept}:
        places = [place for place, one in enumerate(kept) if one["said"] == said]
        for place, one in zip(places, sorted((kept[i] for i in places), key=lambda one: one["at"], reverse=True)):
            order[place] = one
    return sorted(order, key=lambda one: one["past"] != "")


def checked(reply: str, question: str, items) -> dict:
    """Утверждения с подтвержденной ссылкой: `points` – текст, id новости и цитата, `missing` – чего в новостях не
    хватило, `dropped` – сколько утверждений отброшено."""
    raw, kept, dropped = parse_json(reply), [], 0
    listed = raw.get("points") if isinstance(raw.get("points"), list) else []
    for point in listed[:MOST]:
        text = tidy(point.get("text")) if isinstance(point, dict) else ""
        if not (found := _source(point, text, question, items) if text else None):
            dropped += 1
            continue
        item, quote = found
        said, past = NUMBER.sub("#", text), _past(item, quote)
        if past and not DATED.search(text):
            text = f"{text.rstrip('. ')} ({past})"
        if text not in (one["point"]["text"] for one in kept):
            kept.append({"said": said, "past": past, "at": item["published_at"],
                         "point": {"text": text, "news": item["id"], "quote": _shown(item, quote)}})
    if not DATED.search(question):
        kept = _newest_first(kept)
    return {"points": [one["point"] for one in kept], "missing": inside(tidy(raw.get("missing"))), "dropped": dropped}
