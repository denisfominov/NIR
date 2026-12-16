"""Лемматизация и поиск фраз в тексте.

Слова приводятся к начальной форме (pymorphy3), «ё» заменяется на «е». Фраза ищется как последовательность лемм,
поэтому «ценами на сталь» находит фразу «цена на сталь».
"""

import re
from collections.abc import Iterable, Mapping
from functools import lru_cache

import pymorphy3

WORD = re.compile(r"[a-zа-яё0-9]+(?:-[a-zа-яё0-9]+)*")


@lru_cache(maxsize=1)
def _morph():
    return pymorphy3.MorphAnalyzer()


@lru_cache(maxsize=200_000)
def lemma(word: str) -> str:
    return _morph().parse(word)[0].normal_form.replace("ё", "е")


def words(text: str) -> list[str]:
    return WORD.findall(text.lower())


def lemmas(text: str) -> list[str]:
    return [lemma(word) for word in words(text)]


class PhraseMatcher:
    """Находит в тексте фразы, заданные по ключам: {ключ: [фраза, ...]}.

    Результат – {ключ: [найденные фрагменты текста]}. Фрагменты нужны для объяснения, почему новость попала
    в ленту.
    """

    def __init__(self, phrases: Mapping[str, Iterable[str]]):
        self._index: dict[str, list[tuple[tuple[str, ...], str]]] = {}
        for key, items in phrases.items():
            for phrase in items:
                lemmatized = tuple(lemmas(phrase))
                if lemmatized:
                    self._index.setdefault(lemmatized[0], []).append((lemmatized, key))

    def __len__(self):
        return sum(len(entries) for entries in self._index.values())

    def find(self, text: str) -> dict[str, list[str]]:
        surface = words(text)
        tokens = [lemma(word) for word in surface]
        found: dict[str, list[str]] = {}
        for start, token in enumerate(tokens):
            for phrase, key in self._index.get(token, ()):
                if tuple(tokens[start:start + len(phrase)]) == phrase:
                    fragment = " ".join(surface[start:start + len(phrase)])
                    hits = found.setdefault(key, [])
                    if fragment not in hits:
                        hits.append(fragment)
        return found
