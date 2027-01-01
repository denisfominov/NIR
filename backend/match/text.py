"""Лемматизация и поиск фраз в тексте.

Слова приводятся к начальной форме (pymorphy3), «ё» заменяется на «е». Фраза ищется как последовательность лемм,
поэтому «ценами на сталь» находит фразу «цена на сталь».

Название компании бывает обычным словом: «Победа», «Магнит», «Полюс», «Лента», «ПИК». Такое имя (`ambiguous`)
засчитывается, только если в тексте оно похоже на имя собственное: написано с большой буквы и стоит в кавычках или
не в начале предложения, а имя из одних заглавных букв написано заглавными. Иначе «победа хоккеистов» находила бы
авиакомпанию «Победа». Адрес сайта именем не считается: «Лента.ру» – не сеть «Лента».
"""

import re
from collections.abc import Iterable, Mapping
from functools import lru_cache

import pymorphy3

WORD = re.compile(r"[a-zа-яё0-9]+(?:-[a-zа-яё0-9]+)*", re.I)
PROPER_TAGS = {"Name", "Surn", "Patr", "Geox", "Orgn", "Trad", "Abbr"}
QUOTES = "«\"„“'"
SENTENCE = re.compile(r"(?<=[.!?…])\s+|\n+")         # граница предложений
DOMAIN = re.compile(r"\.(?:ру|рф|ru|com)\b", re.I)


@lru_cache(maxsize=1)
def morph():
    return pymorphy3.MorphAnalyzer()


@lru_cache(maxsize=200_000)
def lemma(word: str) -> str:
    return morph().parse(word)[0].normal_form.replace("ё", "е")


def words(text: str) -> list[str]:
    return [word.lower() for word in WORD.findall(text)]


def ambiguous(name: str) -> bool:
    """Имя из одного слова, которое есть в словаре как обычное слово, а не как имя собственное."""
    found = words(name)
    if len(found) != 1:
        return False
    parsed = morph().parse(found[0])[0]
    return parsed.is_known and not PROPER_TAGS & set(re.split(r"[ ,]", str(parsed.tag)))


def inside(text: str, name: str = "") -> str:
    """Фраза для середины предложения: с большой буквы она остается, только если начинается с имени или сокращения.
    `name` – компания, название которой может быть обычным словом: «Лента», «Магнит»."""
    first = WORD.match(text)
    common = first and (len(first[0]) == 1 or first[0][1:].islower()) and ambiguous(first[0])
    return text[:1].lower() + text[1:] if common and lemma(first[0].lower()) not in lemmas(name) else text


def looks_proper(text: str, start: int, end: int) -> bool:
    """Слово text[start:end] написано как имя собственное."""
    word = text[start:end]
    if len(word) > 1 and word.isupper():
        return True
    if not word[:1].isupper():
        return False
    before = text[:start].rstrip()
    return bool(before) and (before[-1] in QUOTES or before[-1] not in ".!?:\n")


@lru_cache(maxsize=150_000)
def lemmas(text: str) -> tuple[str, ...]:
    """Начальные формы слов текста. Результат запоминается: одну новость проверяют на признаки многих компаний."""
    return tuple(lemma(word) for word in words(text))


MODEL = re.compile(r"\b[ABCEHKMOPTXY]{1,3}(?=-?\d)")            # латинские буквы, которые выглядят как русские
ALIKE = str.maketrans("ABCEHKMOPTXY", "АВСЕНКМОРТХУ")


def spellings(phrase: str) -> list[str]:
    """Фраза и ее вариант с русскими буквами в названии модели: в Викиданных самолет записан как «MC-21» латиницей, а
    издания пишут кириллицей."""
    return list(dict.fromkeys((phrase, MODEL.sub(lambda found: found[0].translate(ALIKE), phrase))))


class PhraseMatcher:
    """Находит в тексте фразы, заданные по ключам: {ключ: [фраза, ...]}.

    Результат – {ключ: [найденные фрагменты текста]}. Фрагменты нужны для объяснения, почему новость попала
    в ленту.
    """

    def __init__(self, phrases: Mapping[str, Iterable[str]], strict: Iterable[str] = ()):
        """`strict` – фразы, которые засчитываются, только если написаны как имя собственное."""
        strict = set(strict)
        self._index: dict[str, list[tuple[tuple[str, ...], str, bool, bool]]] = {}
        for key, items in phrases.items():
            for phrase in items:
                for lemmatized in filter(None, map(lemmas, spellings(phrase))):
                    entry = (lemmatized, key, phrase in strict, phrase.isupper() and len(phrase) > 1)
                    self._index.setdefault(lemmatized[0], []).append(entry)

    def __len__(self):
        return sum(len(entries) for entries in self._index.values())

    def find(self, text: str) -> dict[str, list[str]]:
        tokens = lemmas(text)
        if self._index.keys().isdisjoint(tokens):        # быстрая проверка: в большинстве новостей слов профиля нет
            return {}
        matched = [(start, *entry) for start, token in enumerate(tokens) for entry in self._index.get(token, ())
                   if tokens[start:start + len(entry[0])] == entry[0]]
        if not matched:
            return {}
        spans = [match.span() for match in WORD.finditer(text)]
        surface = [text[a:b].lower() for a, b in spans]
        found: dict[str, list[str]] = {}
        for start, phrase, key, strict, upper in matched:
            a, b = spans[start]
            if strict and (DOMAIN.match(text, b) or not (text[a:b].isupper() if upper else looks_proper(text, a, b))):
                continue
            fragment = " ".join(surface[start:start + len(phrase)])
            hits = found.setdefault(key, [])
            if fragment not in hits:
                hits.append(fragment)
        return found
