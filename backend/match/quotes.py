"""Проверка цитат, которыми языковая модель подтверждает свои ответы.

Одни и те же правила действуют для связей M4, оценки влияния и фактов с сайта компании: цитата должна быть в исходном
тексте. Регистр, «ё» и знаки между словами не различаются, форма слова различается. Уточненная проверка M4 и разбор
влияния принимают и другую форму слов (`in_form`), разбор и ответы на вопросы – еще и пропуск слов внутри предложения
(`with_gaps`). Тогда цитатой становится фрагмент самой новости.
"""

import re
from collections import Counter

from backend.match.text import SENTENCE, WORD, lemmas

_QUOTES = str.maketrans({"«": '"', "»": '"', "„": '"', "“": '"', "”": '"', "'": '"', "ё": "е", "Ё": "е",
                         "\u00a0": " ", "–": "-", "—": "-"})


NUMBER = re.compile(r"\d+(?:[.,]\d+)?")
NOT = {"не", "ни", "нет", "без", "кроме"}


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


def _end(found: tuple[str, ...], wanted: tuple[str, ...], start: int) -> int:
    """Где кончается фрагмент, в котором после `start` по порядку стоят все слова цитаты. 0, если такого нет."""
    for word in wanted:
        if word not in found[start:]:
            return 0
        start = found.index(word, start) + 1
    return start


def with_gaps(text: str, quote: str) -> str:
    """Фрагмент предложения со всеми словами цитаты в том же порядке, если модель пропустила часть слов между ними:
    «инфляция ускорилась» вместо «инфляция в России ускорилась». Пропущенных слов должно быть не больше, чем в цитате, и
    отрицания среди них быть не должно, иначе смысл обратный."""
    wanted = lemmas(quote)
    for sentence in SENTENCE.split(text) if len(wanted) > 2 else ():
        spans, found = [word.span() for word in WORD.finditer(sentence)], lemmas(sentence)
        for start in (place for place, word in enumerate(found) if word == wanted[0]):
            end = _end(found, wanted, start)
            piece = sentence[spans[start][0]:spans[end - 1][1]]
            skipped = Counter(found[start:end]) - Counter(wanted)
            if 0 < end <= start + 2 * len(wanted) and not NOT & skipped.keys() and numbers(quote) <= numbers(piece):
                return piece
    return ""


def confirmed(text: str, quote: str) -> str:
    """Цитата, если она есть в тексте, фрагмент текста, если слова те же, но в другой форме или часть слов пропущена,
    иначе пустая строка."""
    quote = quote.strip(" .,;:\"«»…")
    return quote if contains(normalize(text), normalize(quote)) else in_form(text, quote) or with_gaps(text, quote)


def numbers(text: str) -> set[str]:
    return {number.replace(",", ".") for number in NUMBER.findall(text)}


def tidy(value) -> str:
    """Текст из ответа модели без лишних пробелов. Пустое поле бывает и null, и числом."""
    return " ".join(str(value or "").split())
