"""Поиск новостей по словам: новость подходит, если в ней есть все слова запроса в любой форме.

Форма слова из запроса в новости бывает другим словом. «Стали» – это сталь и, гораздо чаще, глагол «стать»: какое из
двух слов стоит в предложении, видно по соседним (`_is_noun`). Остальные формы, которые чаще бывают другим словом
(«суда» – суд и судно), засчитываются с меньшим весом.
"""

import re

from backend.match.bm25 import BM25, is_content
from backend.match.tags import news_text
from backend.match.text import SENTENCE, lemma, morph, words

SURE = 3                   # во сколько раз форма, которая бывает только словом запроса, весит больше неоднозначной
CLAUSE = re.compile(r"(?<!\d)[.,]|[.,](?!\d)|[;:!?…()\n]|\s[–—-]\s")      # граница части предложения, но не «3,5»
UNITS = {"т", "кг", "тыс", "млн", "млрд"}
PREDICATES = {"VERB", "INFN", "GRND", "PRTF", "PRTS"}


def _word_forms(word: str) -> dict[str, str]:
    """Формы слова из запроса и чем заменить их в тексте: самим словом, форму, которая чаще бывает глаголом, – словом с
    восклицательным знаком, остальные неоднозначные – словом со знаком вопроса."""
    parsed = morph().parse(word)
    parsed = [parse for parse in parsed if parse.tag.POS in ("NOUN", "ADJF")] or parsed[:1]
    normal = {form.word.replace("ё", "е"): parse.normal_form.replace("ё", "е")
              for parse in reversed(parsed) for form in parse.lexeme}
    noun = parsed[0].tag.POS == "NOUN"
    return {form: word if lemma(form) == normal[form] else word + ("!" if noun and _tag(form).POS == "VERB" else "?")
            for form in normal}


def _tag(word: str):
    return morph().parse(word)[0].tag


def _agrees(adjective: str, noun: str) -> bool:
    """Согласовано ли прилагательное с существительным в косвенном падеже: «жидкой стали»."""
    cases = {(tag.case, tag.gender) for tag in (parse.tag for parse in morph().parse(noun))
             if tag.POS == "NOUN" and tag.number == "sing"}
    return any(tag.POS in ("ADJF", "PRTF") and tag.number == "sing" and "Fixd" not in tag and tag.case != "nomn"
               and (tag.case, tag.gender) in cases for tag in (parse.tag for parse in morph().parse(adjective)))


def _instrumental(part: list[str]) -> bool:
    """Есть ли слово в творительном падеже без предлога: «стали лидерами», «причиной стали пошлины»."""
    governed = False
    for tag in map(_tag, part):
        if tag.POS == "PREP":
            governed = True
        elif tag.case == "ablt" and not governed:
            return True
        elif tag.POS in ("NOUN", "NPRO"):
            governed = False
    return False


def _is_noun(before: list[str], form: str, after: list[str]) -> bool:
    """Существительное ли форма, которая чаще бывает глаголом. `before` и `after` – слова той же части предложения.
    Существительное стоит после предлога, единицы или другого существительного: «из стали», «млн т стали», «импорт
    стали». После существительного бывает и глагол, его выдает дополнение («цены стали расти», «стали нормой») или
    подлежащее («темой стали пошлины»)."""
    while before and _agrees(before[-1], form):
        before = before[:-1]
    if not before:
        return False
    if _tag(before[-1]).POS == "PREP" or before[-1] in UNITS:
        return True
    if _tag(before[-1]).POS != "NOUN" or \
            _instrumental(before) and not any(_tag(word).POS in PREDICATES for word in before):
        return False
    verb = next((i for i, word in enumerate(after) if _tag(word).POS == "VERB"), None)
    if any(_tag(word).POS in ("INFN", "COMP", "ADJS") for word in after[:verb]) or _instrumental(after[:verb]):
        return False
    subject = after[:1] if verb is None else []             # «импорт стали в США сократился»: подлежащее – импорт
    return not any(word.isdigit() or _tag(word).POS == "NUMR" or _tag(word).POS in ("NOUN", "ADJF", "PRTF", "NPRO")
                   and any(parse.tag.case == "nomn" for parse in morph().parse(word)) for word in subject)


def _tokens(text: str, forms: dict[str, str]) -> list[str]:
    """Слова текста: формы слов запроса заменены по словарю `forms`, остальные – пустой строкой."""
    text = text.replace("ё", "е")
    found = [forms.get(word, "") for word in words(text)]
    if not any(token.endswith("!") for token in found):
        return found
    found = []
    for part in map(words, CLAUSE.split(text)):
        for i, token in enumerate(forms.get(word, "") for word in part):
            if token.endswith("!"):
                token = token[:-1] if _is_noun(part[:i], part[i], part[i + 1:]) else ""
            found.append(token)
    return found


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
    asked = {word.rstrip("?!") for word in forms.values()}
    if not asked:
        return []
    documents = [_tokens(f"{item['title']}\n{news_text(item)}", forms) for item in items]
    index, terms = BM25(documents), [*sorted(asked) * SURE, *(word + "?" for word in sorted(asked))]
    found = [(i, index.score(terms, i)) for i, document in enumerate(documents)
             if (any(document) if any_word else asked <= {word.rstrip("?") for word in document})]
    if any_word:
        found = sorted(found, key=lambda pair: -pair[1])[:any_word]
    return [(items[i], score, _best_sentence(items[i], asked, forms)) for i, score in found]
