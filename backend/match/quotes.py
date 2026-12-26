"""Проверка цитат, которыми языковая модель подтверждает свои ответы.

Одни и те же правила действуют для связей M4, оценки влияния и фактов с сайта компании: цитата должна быть в исходном
тексте. Регистр, «ё» и знаки между словами не различаются, форма слова различается. Уточненная проверка M4 и разбор
влияния принимают и другую форму слов (`in_form`), тогда цитатой становится фрагмент самой новости.
"""

import re

from backend.match.text import WORD, lemmas

_QUOTES = str.maketrans({"«": '"', "»": '"', "„": '"', "“": '"', "”": '"', "'": '"', "ё": "е", "Ё": "е",
                         "\u00a0": " ", "–": "-", "—": "-"})


NUMBER = re.compile(r"\d+(?:[.,]\d+)?")


def normalize(text: str) -> str:
    text = text.translate(_QUOTES).lower()
    return re.sub(r"\s+", " ", text).strip()


def words_of(text: str) -> str:
    return " ".join(re.findall(r"\w+", text))


def contains(text: str, quote: str) -> bool:
    """Цитата есть в тексте целыми словами: «ПИК» не находится внутри «спикер». Слова сравниваются дословно, знаки
    между ними – нет: модель пропускает кавычки и дефисы («группе черкизово», «денежно кредитной»)."""
    words = words_of(quote)
    return bool(words) and f" {words} " in f" {words_of(text)} "


def in_form(text: str, quote: str) -> str:
    """Фрагмент текста с теми же словами, что в цитате, но в другой форме, или пустая строка."""
    wanted, found = lemmas(quote), lemmas(text)
    for start in range(len(found) - len(wanted) + 1) if wanted else ():
        if found[start:start + len(wanted)] == wanted:
            spans = [word.span() for word in WORD.finditer(text)][start:start + len(wanted)]
            return text[spans[0][0]:spans[-1][1]]
    return ""


def confirmed(text: str, quote: str) -> str:
    """Цитата, если она есть в тексте, фрагмент текста, если слова те же, но в другой форме, иначе пустая строка."""
    quote = quote.strip(" .,;:\"«»…")
    return quote if contains(normalize(text), normalize(quote)) else in_form(text, quote)


def numbers(text: str) -> set[str]:
    return {number.replace(",", ".") for number in NUMBER.findall(text)}


def tidy(value) -> str:
    """Текст из ответа модели без лишних пробелов. Пустое поле бывает и null, и числом."""
    return " ".join(str(value or "").split())
