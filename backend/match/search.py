"""Поиск новостей по словам: новость подходит, если в ней есть все слова запроса в любой форме.

Форма, которая чаще бывает другим словом, засчитывается с меньшим весом. «Стали» – это и сталь, и глагол «стать»: без
таких форм запрос «сталь» не нашел бы «производство стали», а с полным весом первыми шли бы новости, где кто-то
«стал» что-то делать.
"""

import re

from backend.match.bm25 import BM25, is_content
from backend.match.tags import news_text
from backend.match.text import lemma, morph, words

SENTENCE = re.compile(r"(?<=[.!?…])\s+|\n+")
SURE = 3                   # во сколько раз форма, которая бывает только словом запроса, весит больше неоднозначной


def _word_forms(word: str) -> dict[str, str]:
    """Формы слова из запроса и чем заменить их в тексте: самим словом, а неоднозначную форму – словом со знаком
    вопроса."""
    parsed = morph().parse(word)
    parsed = [parse for parse in parsed if parse.tag.POS in ("NOUN", "ADJF")] or parsed[:1]
    normal = {form.word.replace("ё", "е"): parse.normal_form.replace("ё", "е")
              for parse in reversed(parsed) for form in parse.lexeme}
    return {form: word if lemma(form) == normal[form] else word + "?" for form in normal}


def _tokens(text: str, forms: dict[str, str]) -> list[str]:
    """Слова текста: формы слов запроса заменены по словарю `forms`, остальные – пустой строкой."""
    return [forms.get(word, "") for word in words(text.replace("ё", "е"))]


def _best_sentence(item, asked: set[str], forms: dict[str, str]) -> str:
    """Предложение, где больше всего разных слов запроса, однозначные формы важнее."""
    def matched(sentence: str) -> int:
        found = set(_tokens(sentence, forms))
        return sum(SURE if word in found else word + "?" in found for word in asked)
    return max(SENTENCE.split(news_text(item)), key=matched)


def search(items, query: str, any_word: int = 0) -> list[tuple[dict, float, str]]:
    """Подходящие новости: сама новость, балл BM25 (слова заголовка считаются дважды) и предложение с запросом. С
    `any_word` подходит новость хотя бы с одним словом, и берется столько новостей с лучшим баллом: вопрос целиком в
    новостях не повторяется."""
    forms: dict[str, str] = {}
    for word in words(query.replace("ё", "е")):
        if is_content(word) and word not in forms:
            forms.update(_word_forms(word))
    asked = {word.rstrip("?") for word in forms.values()}
    if not asked:
        return []
    documents = [_tokens(f"{item['title']}\n{news_text(item)}", forms) for item in items]
    index, terms = BM25(documents), [*sorted(asked) * SURE, *(word + "?" for word in sorted(asked))]
    found = [(i, index.score(terms, i)) for i, document in enumerate(documents)
             if (any(document) if any_word else asked <= {word.rstrip("?") for word in document})]
    if any_word:
        found = sorted(found, key=lambda pair: -pair[1])[:any_word]
    return [(items[i], score, _best_sentence(items[i], asked, forms)) for i, score in found]
