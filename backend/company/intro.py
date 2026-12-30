"""Чем занимается компания, по началу статьи о ней: отрасль и товары.

Раньше отрасль определялась по списку слов. На 24 компаниях эксперимента он верен почти всегда, на случайных – у 14 из
20: «алкогольная компания» и «энергосбытовая организация» в него не попали. Языковая модель читает описание и выбирает
отрасль из списка с пояснениями, поэтому новых слов для новой компании не нужно. Она же выписывает товары, названные в
описании: без них лента компании ничем не отличалась бы от ленты всей отрасли.

Подотрасль внутри выбранной отрасли по-прежнему определяют слова (`wiki.sphere`). Без модели работают одни слова.
"""

from pathlib import Path

from backend import vocabulary
from backend.llm.client import LLMUnavailable, make_client, parse_json
from backend.match.bm25 import is_content
from backend.match.quotes import in_form, tidy
from backend.match.text import lemmas

PROMPT = (Path(__file__).resolve().parents[1] / "llm" / "prompts" / "sphere_v1.md").read_text(encoding="utf-8")
CHARS = 600                                           # начало статьи
MOST = 4                                              # товаров
WAIT = 20                                             # секунд: дольше форма ждать не должна
# отрасли промпта в том же порядке, что в словаре
NAMES = [line[2:].partition(":")[0].lower() for line in PROMPT.splitlines() if line.startswith("- ") and ": " in line]


def _named(text: str, product: str) -> bool:
    """Есть ли товар в описании, хотя бы внутри другого слова: «книги» в «книготорговое», «алкоголь» в «алкогольная»."""
    text = text.lower().replace("ё", "е")
    stems = [word[:max(4, len(word) - 2)] for word in lemmas(product) if is_content(word)]
    return bool(stems) and all(stem in text for stem in stems)


def messages(title: str, about: str) -> list[dict]:
    return [{"role": "system", "content": PROMPT},
            {"role": "user", "content": f"Компания: {title}\nОписание: {about[:CHARS]}"}]


def checked(answer: str, about: str) -> dict:
    """`industry` – ключ отрасли словаря или пустая строка, `products` – товары, которые в описании есть."""
    raw = parse_json(answer)
    said, listed = tidy(raw.get("industry")).lower(), raw.get("products")
    fits = [key for key, name in zip(vocabulary.load()["industries"], NAMES) if said and name.startswith(said)]
    products = [tidy(one) for one in listed[:MOST] if isinstance(one, str)] if isinstance(listed, list) else []
    return {"industry": fits[0] if len(fits) == 1 else "",
            "products": [one for one in dict.fromkeys(products)
                         if one and (in_form(about[:CHARS], one) or _named(about[:CHARS], one))]}


def read(known: dict) -> dict:
    """Карточка компании (`wiki.card`) вместе с тем, что прочла модель. Без статьи или без модели – прежняя."""
    if not known:
        return known
    try:
        answer = make_client(max_tokens=200, timeout=WAIT).chat(messages(known["title"], known["about"]))
    except LLMUnavailable:
        return known
    found = checked(answer, known["about"])
    named = {one.lower() for one in known["products"]}
    return known | {"industry": found["industry"],
                    "products": known["products"] + [one for one in found["products"] if one.lower() not in named]}
